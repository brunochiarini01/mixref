#!/usr/bin/env bash
# One-time setup + launch on macOS (Apple Silicon). Stem separation runs on the Mac's GPU (MPS).
# The separator lives in its own repo (stemsplit). If it is checked out next to this folder it is
# installed from there (refreshed on each launch), otherwise from GitHub.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v ffmpeg >/dev/null; then
  if command -v brew >/dev/null; then brew install ffmpeg; else echo "Install ffmpeg first (https://brew.sh, then: brew install ffmpeg)"; exit 1; fi
fi
PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
fi
.venv/bin/pip install -q -r requirements.txt
if [ -d ../stemsplit ]; then
  # A regular (not editable) install, refreshed on every launch: macOS can mark .venv hidden, and
  # Python then skips the hidden .pth file an editable install relies on.
  .venv/bin/pip install -q ../stemsplit
  .venv/bin/pip install -q --no-deps --force-reinstall ../stemsplit
else
  .venv/bin/pip install -q "stemsplit @ git+https://github.com/brunochiarini01/stemsplit.git"
fi
export MIXREF_MODELS="${MIXREF_MODELS:-$HOME/.cache/mixref/models}"
echo "Open http://localhost:8765"
( sleep 2; open http://localhost:8765 ) &
exec .venv/bin/uvicorn mixref.server:app --port 8765
