#!/usr/bin/env bash
# One-time installer for Voice Cloner (Linux, CPU-only).
#  - installs `uv` (fast Python manager) if missing
#  - downloads the Applio RVC engine (pinned version)
#  - creates a Python 3.12 virtual environment in .venv with CPU-only PyTorch
#  - downloads the base RVC models (~1 GB, first time only)
set -euo pipefail
cd "$(dirname "$0")"

APPLIO_TAG="3.7.2"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# ---- system tools -----------------------------------------------------------
missing=()
command -v ffmpeg >/dev/null || missing+=(ffmpeg)
command -v git >/dev/null || missing+=(git)
if ! { /sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null; } | grep -q libportaudio \
   && ! ls /usr/lib/*/libportaudio.so* /lib/*/libportaudio.so* >/dev/null 2>&1; then
  missing+=(libportaudio2)
fi
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing system packages: ${missing[*]}"
  echo "Install them with:  sudo apt install ${missing[*]}"
  exit 1
fi

# ---- uv ---------------------------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  say "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# ---- Applio engine ----------------------------------------------------------
if [ ! -f third_party/Applio/core.py ]; then
  say "Downloading Applio $APPLIO_TAG"
  mkdir -p third_party
  git -c advice.detachedHead=false clone --depth 1 --branch "$APPLIO_TAG" \
      https://github.com/IAHispano/Applio.git third_party/Applio
fi

# ---- virtual environment ----------------------------------------------------
if [ ! -x .venv/bin/python ]; then
  say "Creating Python 3.12 environment (.venv)"
  uv venv .venv --python 3.12
fi
say "Installing Python packages (CPU PyTorch) – this can take a while"
export UV_HTTP_TIMEOUT=600
uv pip install --python .venv/bin/python -r requirements.txt \
   --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

# ---- base models ------------------------------------------------------------
say "Downloading RVC base models (pretrained HiFi-GAN, ContentVec, RMVPE)"
mkdir -p data/training data/applio_config
( cd third_party/Applio && \
  APPLIO_LOGS_DIR="$PWD/../../data/training" APPLIO_CONFIG_DIR="$PWD/../../data/applio_config" \
  ../../.venv/bin/python core.py prerequisites --pretraineds-hifigan --models --no-exe )

chmod +x run.sh
say "Done!  Start the app with:  ./run.sh"
