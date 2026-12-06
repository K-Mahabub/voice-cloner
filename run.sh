#!/usr/bin/env bash
# Launch Voice Cloner
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Not installed yet. Run ./setup.sh first."
  exit 1
fi
exec .venv/bin/python main.py "$@"
