#!/usr/bin/env bash
# Sync the digital-human code to the Mac Studio and (re)run its setup.
#   DEEPCAM_AVATAR_HOST   default user@your-mac
#   DEEPCAM_AVATAR_KEY    default ~/.ssh/id_ed25519.pub
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${DEEPCAM_AVATAR_HOST:-user@your-mac}"
KEY="${DEEPCAM_AVATAR_KEY:-$HOME/.ssh/id_ed25519.pub}"
REMOTE_DIR="${DEEPCAM_AVATAR_DIR:-deepcam}"
SSH=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -i "$KEY")

echo "[1/2] Syncing avatar/ to ${HOST}:~/${REMOTE_DIR}/avatar ..."
"${SSH[@]}" "$HOST" "mkdir -p ~/${REMOTE_DIR}"
rsync -az --delete -e "${SSH[*]}" \
  --exclude '.venv' --exclude 'third_party' --exclude '__pycache__' \
  --exclude 'assets/prepared' --exclude '*.mp4' \
  "${LOCAL_DIR}/avatar" "${HOST}:${REMOTE_DIR}/"

echo "[2/2] Running setup on ${HOST} ..."
"${SSH[@]}" "$HOST" "cd ~/${REMOTE_DIR}/avatar && ./setup.sh"
