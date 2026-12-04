#!/usr/bin/env bash
# DeepCam Avatar launcher.
#   start_avatar.sh prepare [extra angle images...]   crop/scale photos into assets/prepared/default
#   start_avatar.sh live    [extra live_avatar.py args]  webcam -> preview + OBS virtual camera
#   start_avatar.sh test    <driving.mp4> [out.mp4]      offline render to check quality
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"   # non-interactive ssh shells lack Homebrew

AVATAR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${AVATAR_DIR}/.venv/bin/python"
[ -x "$PY" ] || { echo "Run avatar/setup.sh first"; exit 1; }
cd "$AVATAR_DIR"

FRONT="${AVATAR_FRONT:-assets/source/front.jpeg}"
PREPARED="${AVATAR_PREPARED:-assets/prepared/default}"

cmd="${1:-live}"; shift || true
case "$cmd" in
  prepare)
    exec "$PY" prepare_avatar.py --front "$FRONT" --extra "$@" --out "$PREPARED" ;;
  live)
    exec "$PY" live_avatar.py --avatar "$PREPARED/manifest.json" --preview --vcam "$@" ;;
  test)
    [ $# -ge 1 ] || { echo "usage: start_avatar.sh test <driving.mp4> [out.mp4]"; exit 1; }
    exec "$PY" live_avatar.py --avatar "$PREPARED/manifest.json" --driving "$1" --out "${2:-out_test.mp4}" "${@:3}" ;;
  *)
    echo "usage: start_avatar.sh {prepare|live|test} ..."; exit 1 ;;
esac
