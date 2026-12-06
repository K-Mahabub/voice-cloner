"""Page 2 – use a trained model: Text → Voice (English / Bangla) and Voice → Voice."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from app import config
from app.core import audio_io, model_package, rvc_backend, tts
from app.core.workers import Worker
from app.gui.widgets import AudioPlayerWidget, LogView, RecorderWidget, save_recording


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class UsePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: Worker | None = None
        self.source_wav: Path | None = None
        self._build()
        self.refresh_models()

    # ------------------------------------------------------------------ UI
    def _build(self):
        title = QLabel("Use a voice model")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Type text or record your voice, and hear it in the selected model's voice.")
        subtitle.setObjectName("muted")

        # model selector
        g_model = QGroupBox("Voice model")
        self.model_box = QComboBox()
        self.model_box.currentIndexChanged.connect(self._model_changed)
        imp = QPushButton("📥 Import .vcm…")
        imp.clicked.connect(self._import)
        self.model_info = QLabel("")
        self.model_info.setObjectName("muted")
        row = QHBoxLayout()
        row.addWidget(self.model_box, 1)
        row.addWidget(imp)
        lay = QVBoxLayout(g_model)
        lay.addLayout(row)
        lay.addWidget(self.model_info)

        # shared conversion settings
        g_conv = QGroupBox("Voice settings")
        self.auto_pitch = QCheckBox("Auto-match pitch to the model's voice")
        self.auto_pitch.setChecked(True)
        self.pitch = QSpinBox(); self.pitch.setRange(-24, 24); self.pitch.setSuffix(" semitones")
        self.auto_pitch.toggled.connect(lambda on: self.pitch.setEnabled(not on))
        self.pitch.setEnabled(False)
        self.index_rate = QDoubleSpinBox(); self.index_rate.setRange(0, 1); self.index_rate.setSingleStep(0.05)
        self.index_rate.setValue(0.6)
        self.protect = QDoubleSpinBox(); self.protect.setRange(0, 0.5); self.protect.setSingleStep(0.01)
        self.protect.setValue(0.33)
        form = QFormLayout(g_conv)
        form.addRow(self.auto_pitch)
        form.addRow("Manual pitch shift", self.pitch)
        form.addRow("Voice similarity (index rate)", self.index_rate)
        form.addRow("Protect consonants", self.protect)

        # tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_text_tab(), "📝  Text → Voice")
        self.tabs.addTab(self._build_voice_tab(), "🎙  Voice → Voice")

        # status
        self.status = QLabel("Ready")
        self.status.setObjectName("stage")
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setVisible(False)
        self.busy.setFixedHeight(8)
        self.busy.setTextVisible(False)
        self.log = LogView()
        self.log.setMaximumHeight(110)

        top = QHBoxLayout()
        top.addWidget(g_model, 3)
        top.addWidget(g_conv, 2)

        root = QVBoxLayout(self)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addLayout(top)
        root.addWidget(self.tabs, 1)
        root.addWidget(self.status)
        root.addWidget(self.busy)
        root.addWidget(self.log)

    def _build_text_tab(self) -> QWidget:
        w = QWidget()
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Type what you want to say…   /   আপনি যা বলতে চান তা লিখুন…")
        self.lang = QComboBox(); self.lang.addItems(list(tts.LANGUAGES))
        self.engine = QComboBox()
        self.engine.addItem("Offline (Meta MMS)", "mms")
        self.engine.addItem("Online (Edge neural – better quality)", "edge")
        self.edge_voice = QComboBox()
        self.speed = QDoubleSpinBox(); self.speed.setRange(0.5, 2.0); self.speed.setSingleStep(0.05)
        self.speed.setValue(1.0); self.speed.setSuffix("×")
        self.lang.currentIndexChanged.connect(self._update_edge_voices)
        self.engine.currentIndexChanged.connect(self._update_edge_voices)
        self._update_edge_voices()

        opts = QHBoxLayout()
        for lbl, wid in (("Language", self.lang), ("Engine", self.engine), ("Base voice", self.edge_voice),
                         ("Speed", self.speed)):
            opts.addWidget(QLabel(lbl))
            opts.addWidget(wid)
        opts.addStretch(1)

        self.gen_btn = QPushButton("🔊 Generate speech")
        self.gen_btn.setObjectName("primary")
        self.gen_btn.clicked.connect(self._generate)
        self.base_player = AudioPlayerWidget()
        self.tts_player = AudioPlayerWidget()

        res = QFormLayout()
        res.addRow("Your cloned voice:", self.tts_player)
        res.addRow("Base TTS (before conversion):", self.base_player)

        lay = QVBoxLayout(w)
        lay.addWidget(self.text, 1)
        lay.addLayout(opts)
        lay.addWidget(self.gen_btn, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addLayout(res)
        return w

    def _build_voice_tab(self) -> QWidget:
        w = QWidget()
        self.recorder = RecorderWidget("● Record")
        self.recorder.recorded.connect(self._on_recorded)
        up = QPushButton("📂 Upload audio / video…")
        up.clicked.connect(self._upload_source)
        row = QHBoxLayout()
        row.addWidget(self.recorder, 1)
        row.addWidget(up)
        self.src_player = AudioPlayerWidget()
        self.conv_btn = QPushButton("🔁 Convert to model voice")
        self.conv_btn.setObjectName("primary")
        self.conv_btn.clicked.connect(self._convert)
        self.conv_player = AudioPlayerWidget()
        form = QFormLayout()
        form.addRow("Input:", self.src_player)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.conv_btn)
        btn_row.addStretch(1)
        form.addRow("", btn_row)
        form.addRow("Converted:", self.conv_player)
        lay = QVBoxLayout(w)
        lay.addLayout(row)
        lay.addLayout(form)
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ models
    def refresh_models(self):
        current = self.model_box.currentData()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        for m in model_package.list_models():
            self.model_box.addItem(m["name"], m["name"])
        idx = self.model_box.findData(current)
        self.model_box.setCurrentIndex(idx if idx >= 0 else 0)
        self.model_box.blockSignals(False)
        self._model_changed()

    def _meta(self) -> dict | None:
        name = self.model_box.currentData()
        return model_package.load_meta(model_package.model_dir(name)) if name else None

    def _model_changed(self, *_):
        m = self._meta()
        if not m:
            self.model_info.setText("No models yet — train one on the Train page or import a .vcm file.")
            return
        bits = [f"{m.get('epochs', '?')} epochs"]
        if m.get("median_f0"):
            bits.append(f"voice pitch ≈ {m['median_f0']:.0f} Hz")
        if m.get("dataset_seconds"):
            bits.append(f"{m['dataset_seconds'] / 60:.1f} min of training audio")
        bits.append("index ✓" if m.get("has_index") else "no index")
        self.model_info.setText("   ·   ".join(bits))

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
        self.model_box.setCurrentIndex(self.model_box.findData(name))
        win = self.window()
        if hasattr(win, "train_page"):
            win.train_page.refresh_models()

    def _update_edge_voices(self, *_):
        lang = tts.LANGUAGES[self.lang.currentText()]
        self.edge_voice.clear()
        self.edge_voice.addItems(tts.EDGE_VOICES[lang])
        self.edge_voice.setEnabled(self.engine.currentData() == "edge")

    # ------------------------------------------------------------------ actions
    def _require_model(self) -> Path | None:
        name = self.model_box.currentData()
        if not name:
            QMessageBox.warning(self, "No model", "Select or import a voice model first.")
            return None
        if not rvc_backend.applio_installed():
            QMessageBox.critical(self, "Not installed", "Applio engine not found. Run ./setup.sh first.")
            return None
        return model_package.model_dir(name)

    def _pitch_settings(self) -> tuple[bool, int]:
        return self.auto_pitch.isChecked(), self.pitch.value()

    @staticmethod
    def _pitch_for(ctx, src_wav: Path, meta: dict, auto: bool, manual: int) -> int:
        if not auto:
            return manual
        target = meta.get("median_f0")
        if not target:
            ctx.log("Model has no stored pitch; using 0 semitones.")
            return 0
        ctx.stage("Analysing input pitch…")
        src = audio_io.median_f0([src_wav], max_total_seconds=30)
        st = audio_io.semitones_between(src, target)
        ctx.log(f"Input pitch ≈ {src or 0:.0f} Hz → model ≈ {target:.0f} Hz  ⇒  shift {st:+d} semitones")
        return st

    def _run(self, task, on_ok):
        if self.worker:
            return
        self.worker = Worker(task, self)
        self.worker.log.connect(self.log.append_line)
        self.worker.stage.connect(lambda s, *_: self.status.setText(s))
        self.worker.finished_ok.connect(on_ok)
        self.worker.failed.connect(lambda e: (self.status.setText("❌ Failed"),
                                              QMessageBox.critical(self, "Error", e)))
        self.worker.finished.connect(self._done)
        self.busy.setVisible(True)
        self.gen_btn.setEnabled(False)
        self.conv_btn.setEnabled(False)
        self.worker.start()

    def _done(self):
        self.worker = None
        self.busy.setVisible(False)
        self.gen_btn.setEnabled(True)
        self.conv_btn.setEnabled(True)

    def _generate(self):
        mdir = self._require_model()
        if not mdir:
            return
        text = self.text.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "Text", "Type some text first.")
            return
        meta = self._meta() or {}
        lang, engine = self.lang.currentText(), self.engine.currentData()
        voice, speed = self.edge_voice.currentText(), self.speed.value()
        idx_rate, protect = self.index_rate.value(), self.protect.value()
        auto, manual = self._pitch_settings()
        stamp = _stamp()
        base = config.OUTPUTS_DIR / f"tts_base_{stamp}.wav"
        out = config.OUTPUTS_DIR / f"{mdir.name}_tts_{stamp}.wav"

        def task(ctx):
            ctx.stage("Generating base speech (first use downloads the TTS model)…")
            tts.synthesize(text, lang, engine, base, speed=speed, edge_voice=voice)
            pitch = self._pitch_for(ctx, base, meta, auto, manual)
            ctx.stage(f"Converting to '{mdir.name}' voice (pitch {pitch:+d})…")
            rvc_backend.convert(mdir, base, out, pitch=pitch, index_rate=idx_rate, protect=protect,
                                runner=ctx.runner, on_line=ctx.log)
            return out

        def ok(path):
            self.base_player.set_path(base)
            self.tts_player.set_path(path)
            self.status.setText(f"✅ Done — saved to {path}")
            self.tts_player.play()

        self.log.clear()
        self._run(task, ok)

    def _on_recorded(self, audio, sr):
        p = config.OUTPUTS_DIR / f"input_rec_{_stamp()}.wav"
        save_recording(audio, sr, p)
        self.source_wav = p
        self.src_player.set_path(p)

    def _upload_source(self):
        exts = " ".join(f"*{e}" for e in config.AUDIO_EXTS + config.VIDEO_EXTS)
        f, _ = QFileDialog.getOpenFileName(self, "Choose audio or video", str(Path.home()),
                                           f"Audio / Video ({exts});;All files (*)")
        if not f:
            return
        dst = config.OUTPUTS_DIR / f"input_{_stamp()}.wav"

        def task(ctx):
            ctx.stage(f"Reading audio from {Path(f).name}…")
            return audio_io.to_wav(f, dst)

        def ok(path):
            self.source_wav = Path(path)
            self.src_player.set_path(path)
            self.status.setText("Input ready")

        self._run(task, ok)

    def _convert(self):
        mdir = self._require_model()
        if not mdir:
            return
        if not self.source_wav or not self.source_wav.exists():
            QMessageBox.information(self, "Input", "Record or upload some audio first.")
            return
        meta = self._meta() or {}
        src = self.source_wav
        idx_rate, protect = self.index_rate.value(), self.protect.value()
        auto, manual = self._pitch_settings()
        out = config.OUTPUTS_DIR / f"{mdir.name}_vc_{_stamp()}.wav"

        def task(ctx):
            pitch = self._pitch_for(ctx, src, meta, auto, manual)
            ctx.stage(f"Converting to '{mdir.name}' voice (pitch {pitch:+d})…")
            return rvc_backend.convert(mdir, src, out, pitch=pitch, index_rate=idx_rate,
                                       protect=protect, runner=ctx.runner, on_line=ctx.log)

        def ok(path):
            self.conv_player.set_path(path)
            self.status.setText(f"✅ Done — saved to {path}")
            self.conv_player.play()

        self.log.clear()
        self._run(task, ok)

    def is_busy(self) -> bool:
        return self.worker is not None

    def shutdown(self):
        if self.worker:
            self.worker.request_stop()
            self.worker.wait(5000)
