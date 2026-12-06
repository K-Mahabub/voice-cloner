"""Audio helpers: microphone recording, file import (incl. video), playback, pitch analysis."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

RECORD_SR = 44100


# ---------------------------------------------------------------- import / convert
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def to_wav(src: str | Path, dst: str | Path, sample_rate: int = 44100) -> Path:
    """Convert any audio or video file to a mono 16-bit WAV (video -> audio track only)."""
    src, dst = Path(src), Path(dst)
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is not installed. Install it with: sudo apt install ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-vn",                    # drop video
        "-ac", "1",               # mono
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not dst.exists() or dst.stat().st_size < 1000:
        msg = res.stderr.strip() or "no audio track found"
        raise RuntimeError(f"Could not read audio from '{src.name}': {msg}")
    return dst


def duration(path: str | Path) -> float:
    try:
        info = sf.info(str(path))
        return info.frames / float(info.samplerate)
    except Exception:
        return 0.0


def load_mono(path: str | Path, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if max_seconds:
        data = data[: int(max_seconds * sr)]
    return data, sr


def median_f0(paths, max_total_seconds: float = 90.0) -> float | None:
    """Median fundamental frequency (Hz) of voiced frames across files."""
    import librosa

    f0s = []
    remaining = max_total_seconds
    for p in paths:
        if remaining <= 0:
            break
        y, sr = load_mono(p, max_seconds=remaining)
        remaining -= len(y) / sr
        if len(y) < sr // 2:
            continue
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024)
        f0 = f0[voiced & ~np.isnan(f0)]
        if f0.size:
            f0s.append(f0)
    if not f0s:
        return None
    return float(np.median(np.concatenate(f0s)))


def semitones_between(src_hz: float | None, dst_hz: float | None) -> int:
    """Semitone shift that moves src pitch to dst pitch (clamped to RVC's +-24)."""
    if not src_hz or not dst_hz:
        return 0
    st = 12.0 * np.log2(dst_hz / src_hz)
    return int(max(-24, min(24, round(st))))


# ---------------------------------------------------------------- recording
class Recorder:
    """Simple microphone recorder. start() / stop() -> numpy array. level is 0..1."""

    def __init__(self, sample_rate: int = RECORD_SR):
        self.sample_rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self._stream = None
        self.level = 0.0
        self.started_at = 0.0

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def _callback(self, indata, frames, time_info, status):  # noqa: ARG002
        mono = indata[:, 0].copy()
        self._chunks.append(mono)
        self.level = float(min(1.0, np.sqrt(np.mean(mono**2)) * 6))

    def start(self):
        import sounddevice as sd

        self._chunks = []
        self.level = 0.0
        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", callback=self._callback
        )
        self._stream.start()
        self.started_at = time.time()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.level = 0.0
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._chunks)

    def elapsed(self) -> float:
        return time.time() - self.started_at if self.recording else 0.0

    def save(self, audio: np.ndarray, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), audio, self.sample_rate, subtype="PCM_16")
        return path


# ---------------------------------------------------------------- playback
_play_lock = threading.Lock()


def play(path: str | Path):
    """Play a file asynchronously (stops anything already playing)."""
    import sounddevice as sd

    data, sr = sf.read(str(path), dtype="float32")
    with _play_lock:
        sd.stop()
        sd.play(data, sr)


def stop_playback():
    import sounddevice as sd

    sd.stop()
