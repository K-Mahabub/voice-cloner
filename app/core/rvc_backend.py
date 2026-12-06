"""Thin wrapper around Applio's CLI (core.py): RVC v2 training + inference on CPU.

Every step runs as a subprocess (cwd = Applio dir) so heavy memory is freed when it
ends and training can be stopped by killing its process group.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable

from app import config

LineCB = Callable[[str], None]

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,48}$")
_EPOCH_RE = re.compile(r"\|\s*epoch=(\d+)\s*\|")
_PCT_RE = re.compile(r"(\d{1,3})%\|")
_WEIGHT_RE = re.compile(r"_(\d+)e_(\d+)s\.pth$")


def valid_model_name(name: str) -> bool:
    return bool(_SAFE_NAME.match(name or ""))


def applio_installed() -> bool:
    return (config.APPLIO_DIR / "core.py").exists()


def prerequisites_ready() -> bool:
    models = config.APPLIO_DIR / "rvc" / "models"
    return (models / "predictors" / "rmvpe.pt").exists() and any(
        (models / "embedders" / "contentvec").glob("*")
    )


class StoppedError(RuntimeError):
    pass


class ProcessRunner:
    """Runs one subprocess at a time, streaming merged stdout/stderr line by line."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self.stopped = False

    def run(self, args: list[str], on_line: LineCB | None = None) -> int:
        if self.stopped:
            raise StoppedError("Stopped")
        cmd = [config.python_exe(), "core.py", *map(str, args)]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(config.APPLIO_DIR),
            env=config.applio_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group -> stop() kills workers too
        )
        buf = b""
        assert self._proc.stdout is not None
        while True:
            chunk = self._proc.stdout.read1(4096) if hasattr(self._proc.stdout, "read1") else self._proc.stdout.read(1)
            if not chunk:
                break
            buf += chunk
            # tqdm uses \r; treat it as a line break
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for p in parts:
                line = p.decode("utf-8", "replace").rstrip()
                if line and on_line:
                    on_line(line)
        if buf and on_line:
            on_line(buf.decode("utf-8", "replace").rstrip())
        code = self._proc.wait()
        self._proc = None
        if self.stopped:
            raise StoppedError("Stopped by user")
        return code

    def stop(self):
        self.stopped = True
        p = self._proc
        if p and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


# ------------------------------------------------------------------ setup
def download_prerequisites(runner: ProcessRunner, on_line: LineCB | None = None):
    code = runner.run(["prerequisites", "--pretraineds-hifigan", "--models", "--no-exe"], on_line)
    if code != 0:
        raise RuntimeError("Downloading prerequisite models failed (check internet connection).")


# ------------------------------------------------------------------ training
def training_dir(name: str) -> Path:
    return config.TRAINING_DIR / name


def dataset_dir(name: str) -> Path:
    return config.DATASETS_DIR / name


def can_resume(name: str) -> bool:
    d = training_dir(name)
    return d.exists() and any(d.glob("G_*.pth")) and (d / "extracted").exists()


def last_checkpoint_epoch(name: str) -> int:
    best = 0
    for p in training_dir(name).glob(f"{name}_*e_*s.pth"):
        m = _WEIGHT_RE.search(p.name)
        if m:
            best = max(best, int(m.group(1)))
    return best


def train_pipeline(
    name: str,
    *,
    epochs: int,
    batch_size: int,
    save_every: int,
    cpu_cores: int,
    resume: bool,
    runner: ProcessRunner,
    on_line: LineCB,
    on_stage: Callable[[str, int, int], None],      # (stage label, index, total stages)
    on_progress: Callable[[int, int], None],          # (done, total) within stage
) -> Path:
    """Run preprocess -> extract -> train -> index -> package. Returns model folder."""
    if not valid_model_name(name):
        raise ValueError("Model name may only contain letters, numbers, _ and -")
    ds = dataset_dir(name)
    if not resume and (not ds.exists() or not any(ds.glob("*.wav"))):
        raise RuntimeError("Add at least one recording or audio file first.")

    sr = str(config.TRAIN_SAMPLE_RATE)
    stages = 5

    def pct_cb(line: str):
        on_line(line)
        m = _PCT_RE.search(line)
        if m:
            on_progress(int(m.group(1)), 100)

    if not prerequisites_ready():
        on_stage("Downloading base models (first time only, ~1 GB)", 0, stages)
        download_prerequisites(runner, pct_cb)

    if not resume:
        if training_dir(name).exists():
            shutil.rmtree(training_dir(name))
        on_stage("1/5 Preprocessing audio", 1, stages)
        code = runner.run([
            "preprocess", "--model-name", name, "--dataset-path", ds,
            "--sample-rate", sr, "--cpu-cores", cpu_cores,
            "--cut-preprocess", "Automatic", "--normalization-mode", "post",
        ], pct_cb)
        _check(code, "Preprocessing", name, ["sliced_audios"])

        on_stage("2/5 Extracting pitch & voice features", 2, stages)
        code = runner.run([
            "extract", "--model-name", name, "--f0-method", config.F0_METHOD,
            "--cpu-cores", cpu_cores, "--gpu", "-", "--sample-rate", sr,
            "--embedder-model", config.EMBEDDER,
        ], pct_cb)
        _check(code, "Feature extraction", name, ["extracted"])

    on_stage(f"3/5 Training ({epochs} epochs on CPU — this takes a long time)", 3, stages)
    start_epoch = last_checkpoint_epoch(name) if resume else 0
    on_progress(start_epoch, epochs)

    def train_cb(line: str):
        on_line(line)
        m = _EPOCH_RE.search(line)
        if m:
            on_progress(int(m.group(1)), epochs)

    train_args = [
        "train", "--model-name", name, "--save-every-epoch", min(100, max(1, save_every)),
        "--save-only-latest", "--total-epoch", epochs, "--sample-rate", sr,
        "--batch-size", batch_size, "--gpu", "-", "--pretrained",
        "--vocoder", "HiFi-GAN", "--index-algorithm", "Auto",
    ]
    code = runner.run(train_args, train_cb)
    if code != 0 or not list(training_dir(name).glob(f"{name}_*e_*s.pth")):
        raise RuntimeError("Training failed — see the log above for details.")

    on_stage("4/5 Building retrieval index", 4, stages)
    code = runner.run(["index", "--model-name", name, "--index-algorithm", "Auto"], on_line)
    if code != 0:
        raise RuntimeError("Index generation failed — see the log.")

    on_stage("5/5 Analysing your voice pitch & packaging model", 5, stages)
    return finalize_model(name, epochs)


def _check(code: int, step: str, name: str, must_exist: list[str]):
    d = training_dir(name)
    if code != 0 or not all((d / m).exists() for m in must_exist):
        raise RuntimeError(f"{step} failed — see the log above for details.")


def finalize_model(name: str, epochs: int) -> Path:
    from app.core import audio_io

    d = training_dir(name)
    weights = []
    for p in d.glob(f"{name}_*e_*s.pth"):
        m = _WEIGHT_RE.search(p.name)
        if m:
            weights.append((int(m.group(1)), int(m.group(2)), p))
    if not weights:
        raise RuntimeError("No trained weights found.")
    epoch, step, pth = max(weights)
    index = next(iter(d.glob("*.index")), None)

    out = config.MODELS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pth, out / "model.pth")
    if index:
        shutil.copy2(index, out / "model.index")

    wavs = sorted(dataset_dir(name).glob("*.wav"))
    f0 = audio_io.median_f0(wavs) if wavs else None
    meta = {
        "name": name,
        "sample_rate": config.TRAIN_SAMPLE_RATE,
        "epochs": epoch,
        "target_epochs": epochs,
        "steps": step,
        "f0_method": config.F0_METHOD,
        "embedder": config.EMBEDDER,
        "median_f0": f0,
        "dataset_seconds": round(sum(audio_io.duration(w) for w in wavs), 1),
        "created": datetime.now().isoformat(timespec="seconds"),
        "app_version": config.APP_VERSION,
        "engine": "RVC v2 (Applio)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


# ------------------------------------------------------------------ inference
def convert(
    model_dir: Path,
    input_wav: Path,
    output_wav: Path,
    *,
    pitch: int = 0,
    index_rate: float = 0.5,
    protect: float = 0.33,
    runner: ProcessRunner | None = None,
    on_line: LineCB | None = None,
) -> Path:
    """Convert input_wav into the voice of the model in model_dir."""
    runner = runner or ProcessRunner()
    pth = model_dir / "model.pth"
    idx = model_dir / "model.index"
    if not pth.exists():
        raise RuntimeError(f"Model file missing: {pth}")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "infer", "--input-path", input_wav, "--output-path", output_wav,
        "--pth-path", pth, "--index-path", idx if idx.exists() else "",
        "--pitch", int(max(-24, min(24, pitch))), "--index-rate", index_rate if idx.exists() else 0,
        "--protect", protect, "--f0-method", config.F0_METHOD,
        "--embedder-model", config.EMBEDDER, "--export-format", "WAV",
    ]
    lines: list[str] = []

    def cb(line):
        lines.append(line)
        if on_line:
            on_line(line)

    code = runner.run(args, cb)
    if code != 0 or not output_wav.exists():
        tail = "\n".join(lines[-15:])
        raise RuntimeError(f"Voice conversion failed:\n{tail}")
    return output_wav
