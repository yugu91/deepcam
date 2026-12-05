#!/usr/bin/env bash
# Run the avatar API (:8000) and MediaMTX (RTSP :8554 / RTMP :1935 / SRT :8890) as launchd agents:
# they start at login and are restarted if they exit.
#   service.sh install | restart | stop | status | logs
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

AVATAR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENTS="$HOME/Library/LaunchAgents"
LOGS="$AVATAR_DIR/logs"
API=com.deepcam.avatar-api
MTX=com.deepcam.mediamtx
UID_=$(id -u)

plist() {  # label, log name, program args...
  local label=$1 log=$2; shift 2
  local args=""
  for a in "$@"; do args+="<string>${a}</string>"; done
  cat > "$AGENTS/$label.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>${label}</string>
  <key>ProgramArguments</key><array>${args}</array>
  <key>WorkingDirectory</key><string>${AVATAR_DIR}</string>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>5</integer>
  <key>StandardOutPath</key><string>${LOGS}/${log}.log</string>
  <key>StandardErrorPath</key><string>${LOGS}/${log}.log</string>
</dict></plist>
PLIST
}

load() {  # (re)load an agent; bootout is asynchronous, so wait for it before bootstrapping again
  launchctl bootout "gui/$UID_/$1" 2>/dev/null || true
  for _ in $(seq 1 20); do launchctl print "gui/$UID_/$1" >/dev/null 2>&1 || break; sleep 0.5; done
  launchctl bootstrap "gui/$UID_" "$AGENTS/$1.plist"
}

case "${1:-status}" in
  install)
    command -v mediamtx >/dev/null || brew install mediamtx
    "$AVATAR_DIR/.venv/bin/pip" install -q fastapi uvicorn python-multipart
    mkdir -p "$AGENTS" "$LOGS"
    plist "$MTX" mediamtx "$(command -v mediamtx)" "$AVATAR_DIR/mediamtx.yml"
    plist "$API" avatar-api "$AVATAR_DIR/.venv/bin/python" -m uvicorn avatar_server:app --host 0.0.0.0 --port 8000
    load "$MTX"; load "$API"
    "$0" wait ;;
  restart)
    launchctl kickstart -k "gui/$UID_/$MTX"; launchctl kickstart -k "gui/$UID_/$API"
    "$0" wait ;;
  stop)
    launchctl bootout "gui/$UID_/$API" 2>/dev/null || true
    launchctl bootout "gui/$UID_/$MTX" 2>/dev/null || true
    echo stopped ;;
  wait)
    for _ in $(seq 1 90); do
      if curl -sf http://127.0.0.1:8000/api/health; then echo; echo "Avatar API is UP"; exit 0; fi
      sleep 1
    done
    echo "API not healthy after 90s:"; tail -n 40 "$LOGS/avatar-api.log"; exit 1 ;;
  status)
    launchctl list | grep -E "deepcam" || echo "not installed"
    curl -s -m 3 http://127.0.0.1:8000/api/status || echo "API down"; echo ;;
  logs)
    tail -n 60 "$LOGS/avatar-api.log" "$LOGS/mediamtx.log" ;;
  *) echo "usage: service.sh {install|restart|stop|status|logs}"; exit 1 ;;
esac
