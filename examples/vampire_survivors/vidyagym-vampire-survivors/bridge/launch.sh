#!/bin/sh
# Start Vampire Survivors with the VidyaGym bridge. UnityDoorstop (from the BepInEx build in
# bridge/build/bepinex) is injected with DYLD_INSERT_LIBRARIES and loads BepInEx from the package,
# so nothing is copied into the game install.
# Usage (from the package root): sh bridge/launch.sh <game_dir> <port> <width> <height>
set -u
GAME_DIR="$1"
PORT="$2"
WIDTH="$3"
HEIGHT="$4"
PKG="$(pwd -P)"
ROOT="$PKG/bridge/build/bepinex"
EXE="$GAME_DIR/Vampire_Survivors.app/Contents/MacOS/Vampire Survivors"
# arm64 runs natively on Apple Silicon; VS_ARCH=x86_64 runs the universal binary under Rosetta.
ARCH="${VS_ARCH:-$(uname -m)}"
[ -x "$EXE" ] || { echo "game executable not found: $EXE" >&2; exit 1; }
[ -f "$ROOT/BepInEx/plugins/vidyagym_vampire_survivors.dll" ] || { echo "bridge not built: run vidyagym install" >&2; exit 1; }
mkdir -p "$PKG/.vidyagym"

# Unity rewrites its window prefs (Screenmanager *) in the user's defaults domain when it quits.
# Keep the user's copy and put it back once the game has exited.
DOMAIN=com.poncle.VampireSurvivors
BACKUP="$PKG/.vidyagym/unity-prefs-backup.plist"
if defaults export "$DOMAIN" "$BACKUP" 2>/dev/null; then HAVE_BACKUP=1; else HAVE_BACKUP=0; rm -f "$BACKUP"; fi

export DOORSTOP_ENABLED=1
export DOORSTOP_TARGET_ASSEMBLY="$ROOT/BepInEx/core/BepInEx.Preloader.dll"
export DOORSTOP_IGNORE_DISABLED_ENV=0
export DOORSTOP_MONO_DLL_SEARCH_PATH_OVERRIDE=""
export DOORSTOP_MONO_DEBUG_ENABLED=0
export DOORSTOP_MONO_DEBUG_ADDRESS="127.0.0.1:10000"
export DOORSTOP_MONO_DEBUG_SUSPEND=0
export DOORSTOP_BOOT_CONFIG_OVERRIDE=""
export DOORSTOP_CLR_RUNTIME_CORECLR_PATH=""
export DOORSTOP_CLR_CORLIB_DIR=""
export VIDYAGYM_BRIDGE_PORT="$PORT"
export VIDYAGYM_WINDOW="${WIDTH}x${HEIGHT}"

# arch is a platform binary, so dyld strips DYLD_* from its environment: pass them with -e.
arch -arch "$ARCH" \
  -e DYLD_LIBRARY_PATH="$ROOT" \
  -e DYLD_INSERT_LIBRARIES="$ROOT/libdoorstop.dylib" \
  "$EXE" -screen-fullscreen 0 -screen-width "$WIDTH" -screen-height "$HEIGHT" -logFile - &
GAME=$!

finish() {
  trap '' TERM INT HUP
  kill -TERM "$GAME" 2>/dev/null
  wait "$GAME" 2>/dev/null
  if [ "$HAVE_BACKUP" = 1 ]; then defaults import "$DOMAIN" "$BACKUP" && rm -f "$BACKUP"; fi
  exit 0
}
trap finish TERM INT HUP
wait "$GAME"
STATUS=$?
if [ "$HAVE_BACKUP" = 1 ]; then defaults import "$DOMAIN" "$BACKUP" && rm -f "$BACKUP"; fi
exit $STATUS
