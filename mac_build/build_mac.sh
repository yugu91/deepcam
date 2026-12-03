#!/usr/bin/env bash
# 构建 DeepCam macOS 客户端 (.app)，输出到 mac_build/dist/DeepCam.app
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r ../windows_client/requirements.txt pyinstaller
fi

for i in 1 2 3; do rm -rf build dist 2>/dev/null && break; sleep 1; done
.venv/bin/pyinstaller --noconfirm DeepCam.spec

# ad-hoc 签名，保证摄像头权限弹窗正常工作
codesign --force --deep --sign - dist/DeepCam.app
echo "Built: $(pwd)/dist/DeepCam.app"
