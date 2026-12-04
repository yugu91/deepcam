#!/usr/bin/env bash
# One-time setup for the digital-human (LivePortrait) pipeline on macOS / Apple Silicon.
#   - creates avatar/.venv
#   - clones LivePortrait (pinned commit) into avatar/third_party/LivePortrait
#   - downloads the human LivePortrait weights (~500 MB, animals excluded)
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"   # non-interactive ssh shells lack Homebrew

AVATAR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LP_DIR="${AVATAR_DIR}/third_party/LivePortrait"
LP_COMMIT="9b294b3d0536135442ea73cb01e6cb3ca7029dd3"   # KwaiVGI/LivePortrait main @ 2026-06-02
VENV="${AVATAR_DIR}/.venv"

pick_python() {
  for py in python3.11 python3.12 python3.13 python3; do
    if command -v "$py" >/dev/null 2>&1; then echo "$py"; return; fi
  done
  echo "No python3 found. Install one: brew install python@3.11" >&2
  exit 1
}

echo "[1/4] Python venv"
if [ ! -x "${VENV}/bin/python" ]; then
  PY="$(pick_python)"
  echo "  using $($PY --version)"
  "$PY" -m venv "$VENV"
fi
"${VENV}/bin/pip" install -q --upgrade pip
"${VENV}/bin/pip" install -q -r "${AVATAR_DIR}/requirements.txt"

echo "[2/4] LivePortrait source"
if [ ! -d "${LP_DIR}/.git" ]; then
  mkdir -p "$(dirname "$LP_DIR")"
  git clone https://github.com/KwaiVGI/LivePortrait.git "$LP_DIR"
fi
git -C "$LP_DIR" fetch -q --depth 1 origin "$LP_COMMIT" 2>/dev/null || true
git -C "$LP_DIR" checkout -q "$LP_COMMIT"

echo "[3/4] LivePortrait weights (human only)"
if [ ! -f "${LP_DIR}/pretrained_weights/liveportrait/base_models/warping_module.pth" ]; then
  "${VENV}/bin/hf" download KlingTeam/LivePortrait \
    --local-dir "${LP_DIR}/pretrained_weights" \
    --include "liveportrait/*" --include "insightface/*"
fi

echo "[4/4] Checks"
command -v ffmpeg >/dev/null || echo "  WARNING: ffmpeg not found (needed for RTMP / mp4 output): brew install ffmpeg"
"${VENV}/bin/python" - <<'EOF'
import torch
print("  torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
EOF
echo "Done. Next: avatar/start_avatar.sh prepare   (then: avatar/start_avatar.sh live)"
