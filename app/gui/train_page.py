"""Page 1 – collect voice samples, train an RVC model, manage / export / import models."""
from __future__ import annotations

import os
import re
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from app import config
from app.core import audio_io, model_package, rvc_backend
from app.core.workers import Worker
from app.gui.widgets import LogView, RecorderWidget, fmt_time, save_recording

MIN_RECOMMENDED_MIN = 10


class TrainPage(QWidget):
    models_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: Worker | None = None
        self.import_worker: Worker | None = None
        self._epoch_times: list[tuple[float, int]] = []
        self._build()
        self.refresh_names()
        self.refresh_models()

    # ------------------------------------------------------------------ UI
    def _build(self):
        title = QLabel("Train a voice model")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Record or upload your own voice, then fine-tune an RVC model on it.")
        subtitle.setObjectName("muted")

        # 1. name
        g_name = QGroupBox("1 · Model name")
        self.name_box = QComboBox()
        self.name_box.setEditable(True)
        self.name_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.name_box.lineEdit().setPlaceholderText("e.g. my_voice  (letters, numbers, _ and -)")
        self.name_box.currentTextChanged.connect(self._name_changed)
        lay = QVBoxLayout(g_name)
        lay.addWidget(self.name_box)

        # 2. samples
        g_data = QGroupBox("2 · Voice samples")
        self.recorder = RecorderWidget("● Record voice")
        self.recorder.recorded.connect(self._on_recorded)
        self.upload_btn = QPushButton("📂 Upload audio / video…")
        self.upload_btn.clicked.connect(self._upload)
        top = QHBoxLayout()
        top.addWidget(self.recorder, 1)
        top.addWidget(self.upload_btn)
        self.clip_list = QListWidget()
        self.clip_list.setMinimumHeight(130)
        self.clip_list.itemDoubleClicked.connect(lambda *_: self._play_clip())
        play_b = QPushButton("▶ Play")
        play_b.clicked.connect(self._play_clip)
        stop_b = QPushButton("■ Stop")
        stop_b.clicked.connect(audio_io.stop_playback)
        rm_b = QPushButton("🗑 Remove")
        rm_b.clicked.connect(self._remove_clip)
        row = QHBoxLayout()
        for b in (play_b, stop_b, rm_b):
            row.addWidget(b)
        row.addStretch(1)
        self.total_lbl = QLabel()
        row.addWidget(self.total_lbl)
        hint = QLabel("Tip: speak naturally in a quiet room. 10–30 minutes of clean speech gives the best "
                      "result. Only use your own voice, or a voice you have permission to clone.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        lay = QVBoxLayout(g_data)
        lay.addLayout(top)
        lay.addWidget(self.clip_list)
        lay.addLayout(row)
        lay.addWidget(hint)

        # 3. settings
        g_set = QGroupBox("3 · Training settings")
        self.epochs = QSpinBox(); self.epochs.setRange(1, 2000); self.epochs.setValue(100)
        self.batch = QSpinBox(); self.batch.setRange(1, 32); self.batch.setValue(4)
        self.save_every = QSpinBox(); self.save_every.setRange(1, 100); self.save_every.setValue(5)
        self.cores = QSpinBox(); self.cores.setRange(1, os.cpu_count() or 4)
        self.cores.setValue(max(1, (os.cpu_count() or 4) - 2))
        form = QFormLayout(g_set)
        form.addRow("Epochs", self.epochs)
        form.addRow("Batch size", self.batch)
        form.addRow("Save checkpoint every N epochs", self.save_every)
        form.addRow("CPU cores", self.cores)
        note = QLabel("Running on CPU: expect roughly 1–3 min per epoch for 10 min of audio. "
                      "You can stop at any time and resume later from the last checkpoint.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow(note)

        # 4. run
        g_run = QGroupBox("4 · Train")
        self.start_btn = QPushButton("🚀 Start training")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(lambda: self._start(resume=False))
        self.resume_btn = QPushButton("⏯ Resume")
        self.resume_btn.clicked.connect(lambda: self._start(resume=True))
        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.setEnabled(False)
        brow = QHBoxLayout()
        brow.addWidget(self.start_btn)
        brow.addWidget(self.resume_btn)
        brow.addWidget(self.stop_btn)
        brow.addStretch(1)
        self.stage_lbl = QLabel("Idle")
        self.stage_lbl.setObjectName("stage")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100); self.bar.setValue(0)
        self.eta_lbl = QLabel("")
        self.eta_lbl.setObjectName("muted")
        self.log = LogView()
        self.log.setMinimumHeight(160)
        lay = QVBoxLayout(g_run)
        lay.addLayout(brow)
        lay.addWidget(self.stage_lbl)
        lay.addWidget(self.bar)
        lay.addWidget(self.eta_lbl)
        lay.addWidget(self.log, 1)

        # models
        g_models = QGroupBox("Installed models")
        self.model_list = QListWidget()
        imp = QPushButton("📥 Import .vcm…"); imp.clicked.connect(self._import)
        exp = QPushButton("📤 Export .vcm…"); exp.clicked.connect(self._export)
        ren = QPushButton("✏ Rename"); ren.clicked.connect(self._rename)
        dele = QPushButton("🗑 Delete"); dele.clicked.connect(self._delete)
        mrow = QHBoxLayout()
        for b in (imp, exp, ren, dele):
            mrow.addWidget(b)
        lay = QVBoxLayout(g_models)
        lay.addWidget(self.model_list)
        lay.addLayout(mrow)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 8, 0)
        for w in (g_name, g_data, g_set, g_models):
            ll.addWidget(w)
        ll.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(g_run)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)

        root = QVBoxLayout(self)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(split, 1)

    # ------------------------------------------------------------------ helpers
    def model_name(self) -> str:
        return self.name_box.currentText().strip()

    def _require_name(self) -> str | None:
        name = self.model_name()
        if not rvc_backend.valid_model_name(name):
            QMessageBox.warning(self, "Model name",
                                "Enter a model name using only letters, numbers, _ and - (max 48).")
            return None
        return name

    def refresh_names(self):
        current = self.model_name()
        names = set()
        for base in (config.DATASETS_DIR, config.TRAINING_DIR, config.MODELS_DIR):
            names |= {p.name for p in base.iterdir() if p.is_dir()}
        self.name_box.blockSignals(True)
        self.name_box.clear()
        self.name_box.addItems(sorted(names))
        self.name_box.setEditText(current or (sorted(names)[0] if names else "my_voice"))
        self.name_box.blockSignals(False)
        self._name_changed()

    def _name_changed(self, *_):
        self.refresh_clips()
        name = self.model_name()
        busy = self.worker is not None
        self.resume_btn.setEnabled(not busy and rvc_backend.valid_model_name(name)
                                   and rvc_backend.can_resume(name))

    def refresh_clips(self):
        self.clip_list.clear()
        name = self.model_name()
        total = 0.0
        if rvc_backend.valid_model_name(name):
            for wav in sorted(rvc_backend.dataset_dir(name).glob("*.wav")):
                d = audio_io.duration(wav)
                total += d
                it = QListWidgetItem(f"{wav.name}    ({fmt_time(d)})")
                it.setData(Qt.ItemDataRole.UserRole, str(wav))
                self.clip_list.addItem(it)
        mins = total / 60
        color = "#3fb950" if mins >= MIN_RECOMMENDED_MIN else "#d29922"
        self.total_lbl.setText(f"<b style='color:{color}'>Total: {fmt_time(total)}</b>"
                               f" <span style='color:#8b949e'>(recommended ≥ {MIN_RECOMMENDED_MIN} min)</span>")

    def refresh_models(self):
        self.model_list.clear()
        for m in model_package.list_models():
            f0 = f", {m['median_f0']:.0f} Hz" if m.get("median_f0") else ""
            ep = f"{m.get('epochs', '?')} epochs" if "epochs" in m else "imported"
            it = QListWidgetItem(f"{m['name']}   —  {ep}{f0}")
            it.setData(Qt.ItemDataRole.UserRole, m["name"])
            self.model_list.addItem(it)
        self.models_changed.emit()

    def _selected_model(self) -> str | None:
        it = self.model_list.currentItem()
        if not it:
            QMessageBox.information(self, "Models", "Select a model in the list first.")
            return None
        return it.data(Qt.ItemDataRole.UserRole)

    # ------------------------------------------------------------------ samples
    def _on_recorded(self, audio, sr):
        name = self._require_name()
        if not name:
            return
        path = rvc_backend.dataset_dir(name) / f"rec_{datetime.now():%Y%m%d_%H%M%S}.wav"
        save_recording(audio, sr, path)
        self.refresh_names()

    def _upload(self):
        name = self._require_name()
        if not name:
            return
        exts = " ".join(f"*{e}" for e in config.AUDIO_EXTS + config.VIDEO_EXTS)
        files, _ = QFileDialog.getOpenFileNames(self, "Choose audio or video files", str(Path.home()),
                                                f"Audio / Video ({exts});;All files (*)")
        if not files:
            return
        dest_dir = rvc_backend.dataset_dir(name)

        def task(ctx):
            done = []
            for i, f in enumerate(files, 1):
                ctx.stage(f"Importing {Path(f).name} ({i}/{len(files)})")
                stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(f).stem)[:40]
                dst = dest_dir / f"{stem}_{datetime.now():%H%M%S}_{i}.wav"
                audio_io.to_wav(f, dst, sample_rate=44100)
                done.append(dst)
            return done

        self.upload_btn.setEnabled(False)
        w = Worker(task, self)
        w.stage.connect(lambda s, *_: self.stage_lbl.setText(s))
        w.finished_ok.connect(lambda r: (self.stage_lbl.setText(f"Imported {len(r)} file(s)"),
                                         self.refresh_names()))
        w.failed.connect(lambda e: QMessageBox.critical(self, "Import failed", e))
        w.finished.connect(lambda: self.upload_btn.setEnabled(True))
        self.import_worker = w
        w.start()

    def _play_clip(self):
        it = self.clip_list.currentItem()
        if it:
            audio_io.play(it.data(Qt.ItemDataRole.UserRole))

    def _remove_clip(self):
        it = self.clip_list.currentItem()
        if not it:
            return
        p = Path(it.data(Qt.ItemDataRole.UserRole))
        if QMessageBox.question(self, "Remove", f"Delete sample '{p.name}'?") == QMessageBox.StandardButton.Yes:
            audio_io.stop_playback()
            p.unlink(missing_ok=True)
            self.refresh_clips()

    # ------------------------------------------------------------------ training
    def _start(self, resume: bool):
        name = self._require_name()
        if not name or self.worker:
            return
        if not rvc_backend.applio_installed():
            QMessageBox.critical(self, "Not installed", "Applio engine not found. Run ./setup.sh first.")
            return
        if not resume:
            secs = sum(audio_io.duration(p) for p in rvc_backend.dataset_dir(name).glob("*.wav"))
            if secs < 10:
                QMessageBox.warning(self, "Not enough audio", "Add at least 10 seconds of voice (10+ minutes recommended).")
                return
            if secs < 60 * 3 and QMessageBox.question(
                    self, "Short dataset",
                    f"You only have {fmt_time(secs)} of audio. Quality will be limited. Train anyway?"
            ) != QMessageBox.StandardButton.Yes:
                return
            if rvc_backend.can_resume(name) and QMessageBox.question(
                    self, "Restart training",
                    "A previous training run exists for this name. Starting over deletes it. Continue?"
            ) != QMessageBox.StandardButton.Yes:
                return

        epochs, batch, save_every, cores = (self.epochs.value(), self.batch.value(),
                                            self.save_every.value(), self.cores.value())

        def task(ctx):
            return rvc_backend.train_pipeline(
                name, epochs=epochs, batch_size=batch, save_every=save_every, cpu_cores=cores,
                resume=resume, runner=ctx.runner, on_line=ctx.log,
                on_stage=ctx.stage, on_progress=ctx.progress,
            )

        self.log.clear()
        self._epoch_times = []
        self._current_stage = ""
        self.worker = Worker(task, self)
        self.worker.log.connect(self.log.append_line)
        self.worker.stage.connect(self._on_stage)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.stopped.connect(self._on_stopped)
        self.worker.finished.connect(self._on_thread_end)
        self._set_running(True)
        self.worker.start()

    def _stop(self):
        if self.worker:
            self.stage_lbl.setText("Stopping…")
            self.worker.request_stop()

    def _set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.resume_btn.setEnabled(not running and rvc_backend.can_resume(self.model_name()))
        self.stop_btn.setEnabled(running)
        self.name_box.setEnabled(not running)
        self.recorder.setEnabled(not running)
        self.upload_btn.setEnabled(not running)

    def _on_stage(self, label, idx, total):
        self._current_stage = label
        self.stage_lbl.setText(label)
        self.bar.setValue(0)
        self.eta_lbl.setText("")

    def _on_progress(self, done, total):
        if total <= 0:
            return
        self.bar.setValue(int(100 * done / total))
        if "Training" in getattr(self, "_current_stage", ""):
            self.bar.setFormat(f"{done}/{total}  (%p%)")
            now = time.time()
            self._epoch_times.append((now, done))
            if len(self._epoch_times) >= 2:
                (t0, e0), (t1, e1) = self._epoch_times[0], self._epoch_times[-1]
                if e1 > e0:
                    per = (t1 - t0) / (e1 - e0)
                    self.eta_lbl.setText(f"≈ {per / 60:.1f} min / epoch   ·   remaining ≈ {fmt_time(per * (total - e1))}")
        else:
            self.bar.setFormat("%p%")

    def _on_done(self, out_dir):
        self.stage_lbl.setText("✅ Training complete — model is ready on the “Use” page.")
        self.bar.setValue(100)
        self.refresh_models()
        QMessageBox.information(self, "Done", f"Model '{Path(out_dir).name}' trained and installed.\n"
                                              "Use “Export .vcm” to save a portable copy.")

    def _on_failed(self, err):
        self.stage_lbl.setText("❌ Failed")
        QMessageBox.critical(self, "Training failed", err)

    def _on_stopped(self):
        self.stage_lbl.setText("⏸ Stopped. Press “Resume” to continue from the last checkpoint.")

    def _on_thread_end(self):
        self.worker = None
        self._set_running(False)
        self.refresh_names()

    def is_busy(self) -> bool:
        return self.worker is not None

    def shutdown(self):
        if self.worker:
            self.worker.request_stop()
            self.worker.wait(10000)

    # ------------------------------------------------------------------ model management
    def _import(self):
        f, _ = QFileDialog.getOpenFileName(self, "Import voice model", str(Path.home()),
                                           f"Voice model (*{config.MODEL_EXT});;All files (*)")
        if not f:
            return
        try:
            name = model_package.import_vcm(f)
        except Exception as e:
            QMessageBox.critical(self, "Import failed", str(e))
            return
        self.refresh_models()
        QMessageBox.information(self, "Imported", f"Model installed as '{name}'.")

    def _export(self):
        name = self._selected_model()
        if not name:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export voice model",
                                              str(Path.home() / f"{name}{config.MODEL_EXT}"),
                                              f"Voice model (*{config.MODEL_EXT})")
        if dest:
            try:
                out = model_package.export_vcm(name, dest)
                QMessageBox.information(self, "Exported", f"Saved to:\n{out}")
            except Exception as e:
                QMessageBox.critical(self, "Export failed", str(e))

    def _rename(self):
        name = self._selected_model()
        if not name:
            return
        new, ok = QInputDialog.getText(self, "Rename model", "New name:", text=name)
        if ok and new and new != name:
            try:
                model_package.rename_model(name, new.strip())
            except Exception as e:
                QMessageBox.warning(self, "Rename", str(e))
            self.refresh_models()

    def _delete(self):
        name = self._selected_model()
        if not name:
            return
        if QMessageBox.question(self, "Delete model",
                                f"Delete installed model '{name}'?\n(Your recordings and training "
                                "checkpoints are kept.)") == QMessageBox.StandardButton.Yes:
            model_package.delete_model(name)
            self.refresh_models()
