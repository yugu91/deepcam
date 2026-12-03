#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${DEEPCAM_PYTHON:-$HOME/deep-live-cam/venv/bin/python}"
PORT="${DEEPCAM_API_PORT:-8000}"

echo "[1/2] Starting MediaMTX container..."
(cd "$SCRIPT_DIR" && docker compose up -d)

echo "[2/2] Starting DeepCam FastAPI service on 0.0.0.0:${PORT}..."
cd "$SCRIPT_DIR"
exec "$VENV_PY" -m uvicorn server:app --host 0.0.0.0 --port "$PORT"
