"""Reusable GUI widgets: microphone recorder, audio player, log view."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QWidget,
)

from app.core import audio_io


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class RecorderWidget(QWidget):
    """[● Record] 00:12 [level meter]. Emits recorded(audio, sample_rate) on stop."""

    recorded = Signal(object, int)

    def __init__(self, label: str = "● Record", parent=None):
        super().__init__(parent)
        self._label = label
        self.rec = audio_io.Recorder()
        self.btn = QPushButton(label)
        self.btn.setObjectName("recordButton")
        self.btn.setMinimumWidth(130)
        self.btn.clicked.connect(self.toggle)
        self.time_lbl = QLabel("00:00")
        self.time_lbl.setMinimumWidth(48)
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(10)
        self.meter.setObjectName("levelMeter")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.btn)
        lay.addWidget(self.time_lbl)
        lay.addWidget(self.meter, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._tick)

    def toggle(self):
        if self.rec.recording:
            audio = self.rec.stop()
            self.timer.stop()
            self.meter.setValue(0)
            self.btn.setText(self._label)
            self.btn.setProperty("active", False)
            self._restyle()
            if audio.size < self.rec.sample_rate * 0.5:
                QMessageBox.warning(self, "Recording", "Recording is too short.")
                return
            self.recorded.emit(audio, self.rec.sample_rate)
        else:
            try:
                self.rec.start()
            except Exception as e:
                QMessageBox.critical(self, "Microphone", f"Could not open the microphone:\n{e}")
                return
            self.btn.setText("■ Stop")
            self.btn.setProperty("active", True)
            self._restyle()
            self.timer.start()

    def _restyle(self):
        self.btn.style().unpolish(self.btn)
        self.btn.style().polish(self.btn)

    def _tick(self):
        self.time_lbl.setText(fmt_time(self.rec.elapsed()))
        self.meter.setValue(int(self.rec.level * 100))


class AudioPlayerWidget(QWidget):
    """Shows a result file with Play / Stop / Save as… buttons."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path: Path | None = None
        self.info = QLabel("No audio yet")
        self.info.setObjectName("muted")
        self.play_btn = QPushButton("▶ Play")
        self.stop_btn = QPushButton("■")
        self.stop_btn.setFixedWidth(40)
        self.save_btn = QPushButton("💾 Save as…")
        self.play_btn.clicked.connect(self.play)
        self.stop_btn.clicked.connect(audio_io.stop_playback)
        self.save_btn.clicked.connect(self.save_as)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.play_btn)
        lay.addWidget(self.stop_btn)
        lay.addWidget(self.save_btn)
        lay.addWidget(self.info, 1)
        self.set_path(None)

    def set_path(self, path):
        self.path = Path(path) if path else None
        ok = bool(self.path and self.path.exists())
        for b in (self.play_btn, self.stop_btn, self.save_btn):
            b.setEnabled(ok)
        if ok:
            self.info.setText(f"{self.path.name}  ({audio_io.duration(self.path):.1f} s)")
        else:
            self.info.setText("No audio yet")

    def play(self):
        if self.path:
            try:
                audio_io.play(self.path)
            except Exception as e:
                QMessageBox.warning(self, "Playback", str(e))

    def save_as(self):
        if not self.path:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Save audio", str(Path.home() / self.path.name),
                                              "WAV audio (*.wav)")
        if dest:
            if not dest.lower().endswith(".wav"):
                dest += ".wav"
            shutil.copy2(self.path, dest)


class LogView(QPlainTextEdit):
    """Read-only log; consecutive progress-bar lines overwrite each other."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(3000)
        self.setFont(QFont("Monospace", 9))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._last_was_bar = False

    def append_line(self, line: str):
        is_bar = "%|" in line or "it/s]" in line or "s/it]" in line
        if is_bar and self._last_was_bar:
            cur = self.textCursor()
            cur.movePosition(QTextCursor.MoveOperation.End)
            cur.select(QTextCursor.SelectionType.BlockUnderCursor)
            cur.removeSelectedText()
            self.appendPlainText(line)
        else:
            self.appendPlainText(line)
        self._last_was_bar = is_bar
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


def save_recording(audio: np.ndarray, sr: int, path: Path) -> Path:
    rec = audio_io.Recorder(sr)
    return rec.save(audio, path)


def busy_cursor(widget: QWidget, on: bool):
    if on:
        widget.setCursor(Qt.CursorShape.BusyCursor)
    else:
        widget.unsetCursor()
