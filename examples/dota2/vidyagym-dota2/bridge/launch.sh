#!/bin/sh
# Start Dota 2 with its console on <port>+1 and the VidyaGym bridge helper on <port>.
# The helper loads the vidyagym_dota2 custom game (placed by `vidyagym install`) through the
# console and exits when the game exits. Nothing here is saved to the user's settings.
# Usage: sh bridge/launch.sh <game_dir> <port> <width> <height> <python>
set -eu
GAME_DIR="$1"; PORT="${VIDYAGYM_BRIDGE_PORT:-$2}"; WIDTH="$3"; HEIGHT="$4"; PYTHON="$5"
NETCON=$((PORT + 1))
"$PYTHON" bridge/server.py --port "$PORT" --netcon "$NETCON" --game-dir "$GAME_DIR" &
exec "$GAME_DIR/game/bin/osx64/dota2.app/Contents/MacOS/dota2" \
  -novid -windowed -noborder -w "$WIDTH" -h "$HEIGHT" -insecure -nosound -condebug -netconport "$NETCON"
