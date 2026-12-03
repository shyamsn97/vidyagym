#!/bin/sh
# Start Slay the Spire 2 with the VidyaGym bridge mod (macOS or Linux).
# Usage: sh bridge/launch.sh <game_dir> <port> <width> <height> <python>
set -eu
GAME_DIR="$1"; PORT="$2"; WIDTH="$3"; HEIGHT="$4"; PYTHON="$5"
"$PYTHON" bridge/prepare_settings.py "$WIDTH" "$HEIGHT"
export VIDYAGYM_BRIDGE_PORT="$PORT"

if [ "$(uname -s)" = "Darwin" ]; then
  exec "$GAME_DIR/SlayTheSpire2.app/Contents/MacOS/Slay the Spire 2"
fi

BIN="$GAME_DIR/SlayTheSpire2"
chmod +x "$BIN" 2>/dev/null || true
exec "$BIN" --rendering-driver vulkan --windowed --resolution "${WIDTH}x${HEIGHT}"
