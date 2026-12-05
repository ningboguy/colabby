#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if [ -d "$HOME/.local/share/fnm/node-versions/v24.22.3/installation/bin" ]; then
  export PATH="$HOME/.local/share/fnm/node-versions/v24.22.3/installation/bin:$PATH"
fi

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

HOST="${COLABBY_HOST:-127.0.0.1}"
PORT="${COLABBY_PORT:-8788}"

export PYTHONPATH="$ROOT_DIR/api:${PYTHONPATH:-}"
exec "$ROOT_DIR/venv/bin/python3" -m uvicorn colabby.main:app \
  --host "$HOST" \
  --port "$PORT" \
  --workers 1 \
  --proxy-headers \
  --forwarded-allow-ips "127.0.0.1,::1" \
  --timeout-graceful-shutdown 5
