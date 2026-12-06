"""Background workers so the GUI never freezes."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from app.core.rvc_backend import ProcessRunner, StoppedError


class TaskContext:
    """Handed to the task function: callbacks (thread-safe via Qt signals) + stop support."""

    def __init__(self, worker: "Worker"):
        self._w = worker
        self.runner = ProcessRunner()

    def log(self, line: str):
        self._w.log.emit(line)

    def stage(self, label: str, idx: int = 0, total: int = 0):
        self._w.stage.emit(label, idx, total)

    def progress(self, done: int, total: int):
        self._w.progress.emit(int(done), int(total))


class Worker(QThread):
    log = Signal(str)
    stage = Signal(str, int, int)
    progress = Signal(int, int)
    finished_ok = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, fn: Callable[[TaskContext], Any], parent=None):
        super().__init__(parent)
        self._fn = fn
        self.ctx = TaskContext(self)

    def run(self):
        try:
            result = self._fn(self.ctx)
        except StoppedError:
            self.stopped.emit()
        except Exception as e:  # report every error to the UI
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(e))
        else:
            self.finished_ok.emit(result)

    def request_stop(self):
        self.ctx.runner.stop()
