#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Server addresses live in deploy.env (gitignored); see deploy.env.example.
if [ -f "${LOCAL_DIR}/deploy.env" ]; then source "${LOCAL_DIR}/deploy.env"; fi
REMOTE_HOST="${DEEPCAM_REMOTE:?set DEEPCAM_REMOTE=user@host in deploy.env (see deploy.env.example)}"
REMOTE_DIR="${DEEPCAM_REMOTE_DIR:-~/deepcam}"

echo "[1/3] Syncing project to ${REMOTE_HOST}:${REMOTE_DIR} ..."
rsync -avz --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '.venv' \
  --exclude 'mac_build' \
  --exclude 'windows_client' \
  --exclude '*.zip' \
  --exclude 'uploads' \
  --exclude '*.pid' \
  --exclude '*.log' \
  "${LOCAL_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "[2/3] Installing FastAPI dependencies & starting MediaMTX ..."
ssh "${REMOTE_HOST}" "
  set -e
  chmod +x ~/deepcam/server/start_service.sh
  ~/deep-live-cam/venv/bin/pip install -q -r ~/deepcam/server/requirements.txt
  cd ~/deepcam/server && docker compose up -d
"

echo "[3/3] Restarting DeepCam API service (port 8000) ..."
ssh "${REMOTE_HOST}" "
  set -e
  if [ -f ~/deepcam/server.pid ]; then
    OLD_PID=\$(cat ~/deepcam/server.pid)
    kill \"\$OLD_PID\" 2>/dev/null || true
    sleep 1
    kill -9 \"\$OLD_PID\" 2>/dev/null || true
    rm -f ~/deepcam/server.pid
  fi
  fuser -k 8000/tcp 2>/dev/null || true
  sleep 1
  cd ~/deepcam/server
  nohup ~/deep-live-cam/venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8000 > ~/deepcam/server.log 2>&1 < /dev/null &
  echo \$! > ~/deepcam/server.pid
  for i in \$(seq 1 20); do
    if curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
      echo 'DeepCam API is UP!'
      curl -s http://127.0.0.1:8000/api/health
      echo
      exit 0
    fi
    sleep 1
  done
  echo 'Service failed to become healthy within 20s. Last log lines:'
  tail -n 30 ~/deepcam/server.log
  exit 1
"
