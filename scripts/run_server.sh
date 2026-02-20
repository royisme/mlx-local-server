#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/Users/royzhu/software/myproject/python/voiceserver"
ENV_FILE="$ROOT_DIR/.env"
LOG_DIR="$ROOT_DIR/logs"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

HOST="${VOICESERVER_HOST:-127.0.0.1}"
PORT="${VOICESERVER_PORT:-8000}"
LOG_LEVEL="${VOICESERVER_LOG_LEVEL:-info}"

mkdir -p "$LOG_DIR"

cd "$ROOT_DIR"
exec .venv/bin/uvicorn app:app \
  --host "$HOST" \
  --port "$PORT" \
  --log-level "$LOG_LEVEL" \
  --access-log \
  --log-config deploy/uvicorn-log.json
