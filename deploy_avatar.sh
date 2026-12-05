#!/usr/bin/env bash
# Sync the digital-human code to the Mac Studio and (re)run its setup.
#   DEEPCAM_AVATAR_HOST   user@host of the Mac Studio (required)
#   DEEPCAM_AVATAR_KEY    SSH key passed to ssh -i (default ~/.ssh/id_ed25519)
# Set them in deploy.env (gitignored; see deploy.env.example) or in the environment.
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${LOCAL_DIR}/deploy.env" ]; then source "${LOCAL_DIR}/deploy.env"; fi
HOST="${DEEPCAM_AVATAR_HOST:?set DEEPCAM_AVATAR_HOST=user@host in deploy.env (see deploy.env.example)}"
KEY="${DEEPCAM_AVATAR_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="${DEEPCAM_AVATAR_DIR:-deepcam}"
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -i "$KEY")

echo "[1/3] Syncing avatar/ to ${HOST}:~/${REMOTE_DIR}/avatar ..."
"${SSH[@]}" "$HOST" "mkdir -p ~/${REMOTE_DIR}"
rsync -az --delete -e "${SSH[*]}" \
  --exclude '.venv' --exclude 'third_party' --exclude '__pycache__' \
  --exclude 'assets/prepared' --exclude 'assets/uploads' --exclude 'logs' --exclude '*.mp4' \
  "${LOCAL_DIR}/avatar" "${HOST}:${REMOTE_DIR}/"

echo "[2/3] Running setup on ${HOST} ..."
"${SSH[@]}" "$HOST" "cd ~/${REMOTE_DIR}/avatar && ./setup.sh"

echo "[3/3] (Re)starting avatar API :8000 + MediaMTX on ${HOST} ..."
"${SSH[@]}" "$HOST" "cd ~/${REMOTE_DIR}/avatar && ./service.sh install"
