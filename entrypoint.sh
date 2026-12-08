#!/usr/bin/env bash
set -euo pipefail

export DISPLAY=:92
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-user}"
export XAUTHORITY="$XDG_RUNTIME_DIR/Xauthority"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$HOME/.cache/matplotlib}"
export PYTHONDONTWRITEBYTECODE=1

PORT="${PORT:-7860}"
SCREEN_RESOLUTION="${SCREEN_RESOLUTION:-1440x900x24}"
WORKSPACE_DIR="${WORKSPACE_DIR:-/data/workspace}"

mkdir -p "$XDG_RUNTIME_DIR" "$MPLCONFIGDIR" "$WORKSPACE_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

touch "$XAUTHORITY"
xauth -q -f "$XAUTHORITY" add "$DISPLAY" . "$(mcookie)"

children=()
cleanup() {
    if (("${#children[@]}" > 0)); then
        kill "${children[@]}" 2>/dev/null || true
        wait "${children[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

Xvfb "$DISPLAY" -screen 0 "$SCREEN_RESOLUTION" -nolisten tcp -auth "$XAUTHORITY" &
children+=("$!")

for _ in {1..60}; do
    if xdpyinfo >/dev/null 2>&1; then break; fi
    sleep 0.1
done
xdpyinfo >/dev/null

openbox &
children+=("$!")

x11vnc -localhost -nopw -forever -shared -rfbport 5912 -noxdamage -defer 40 -wait 25 -quiet &
children+=("$!")

websockify --web /app/web "0.0.0.0:${PORT}" 127.0.0.1:5912 &
children+=("$!")

cd /app/project
/opt/venv/bin/python -B -m rainbowmc.research_workspace --workspace "$WORKSPACE_DIR" gui &
children+=("$!")

wait -n "${children[@]}"
