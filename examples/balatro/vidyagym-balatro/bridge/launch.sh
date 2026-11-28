#!/bin/sh
# Start Balatro with the VidyaGym bridge, injected by Lovely from this package's own mod
# directory (the user's Mods folder and the game install are not used or changed).
# Usage: sh bridge/launch.sh <game_dir> <port> <width> <height>
set -eu
GAME_DIR="$1"; PORT="$2"; WIDTH="$3"; HEIGHT="$4"
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/build/liblovely.dylib" ] || { echo "run 'vidyagym install' first (bridge/build is missing)" >&2; exit 1; }
export VIDYAGYM_BRIDGE_PORT="$PORT" VIDYAGYM_WIDTH="$WIDTH" VIDYAGYM_HEIGHT="$HEIGHT"
export LOVELY_MOD_DIR="$HERE/build/mods"
export DYLD_INSERT_LIBRARIES="$HERE/build/liblovely.dylib"
cd "$GAME_DIR"
exec "./Balatro.app/Contents/MacOS/love"
