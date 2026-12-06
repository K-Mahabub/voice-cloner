"""Central paths and constants for Voice Cloner."""
import os
import sys
from pathlib import Path

APP_NAME = "Voice Cloner"
APP_VERSION = "1.0.0"
MODEL_EXT = ".vcm"

ROOT = Path(__file__).resolve().parent.parent
APPLIO_DIR = ROOT / "third_party" / "Applio"
DATA_DIR = ROOT / "data"
DATASETS_DIR = DATA_DIR / "datasets"    # raw clips per model: datasets/<name>/*.wav
TRAINING_DIR = DATA_DIR / "training"    # Applio working dirs: training/<name>/...
MODELS_DIR = DATA_DIR / "models"        # finished models: models/<name>/{model.pth,model.index,meta.json}
OUTPUTS_DIR = DATA_DIR / "outputs"      # generated audio
TMP_DIR = DATA_DIR / "tmp"

TRAIN_SAMPLE_RATE = 40000
F0_METHOD = "rmvpe"
EMBEDDER = "contentvec"

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".flv", ".m4v")

for _d in (DATASETS_DIR, TRAINING_DIR, MODELS_DIR, OUTPUTS_DIR, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def python_exe() -> str:
    """The interpreter used for Applio subprocesses (same venv as the app)."""
    return sys.executable


def applio_env() -> dict:
    """Environment for Applio subprocesses: keep all its data inside this project."""
    env = os.environ.copy()
    env["APPLIO_LOGS_DIR"] = str(TRAINING_DIR)
    env["APPLIO_CONFIG_DIR"] = str(DATA_DIR / "applio_config")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
    return env
