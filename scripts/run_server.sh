#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/Users/royzhu/software/myproject/python/voiceserver"
ENV_FILE="$ROOT_DIR/.env"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

HOST="${VOICESERVER_HOST:-127.0.0.1}"
PORT="${VOICESERVER_PORT:-8000}"
PRELOAD="${VOICESERVER_PRELOAD:-1}"

cd "$ROOT_DIR"
VOICESERVER_PRELOAD="$PRELOAD" .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT"
