#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:$PATH"
if [ -d "$HOME/.local/share/fnm/node-versions/v24.22.3/installation/bin" ]; then
  export PATH="$HOME/.local/share/fnm/node-versions/v24.22.3/installation/bin:$PATH"
fi

if [ ! -f ".env" ]; then
  "$ROOT_DIR/venv/bin/python3" scripts/init_env.py
fi

export PYTHONPATH="$ROOT_DIR/api:${PYTHONPATH:-}"
exec "$ROOT_DIR/venv/bin/python3" -m uvicorn colabby.main:app --host 127.0.0.1 --port 8788 --reload --timeout-graceful-shutdown 2
