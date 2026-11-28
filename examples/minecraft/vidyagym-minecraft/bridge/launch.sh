#!/usr/bin/env bash
# Starts Minecraft 1.21.1 as a Fabric development client (Loom `runClient`) with the bridge mod,
# listening on the given port. Usage: bridge/launch.sh <port> <width> <height>
#
# Everything the game writes (options.txt, the throwaway world, logs) goes to the package's own
# .vidyagym/run directory; the user's .minecraft folder is never read or written. The player is
# an offline dev account, so no login is needed.
set -euo pipefail
PORT="${1:?usage: launch.sh <port> <width> <height>}"
WIDTH="${2:-1280}"
HEIGHT="${3:-720}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$HERE/../.vidyagym/run"
mkdir -p "$RUN"

# Gradle and Minecraft 1.21.1 need Java 21 or newer; prefer a 21 when several are installed.
if [ -z "${JAVA_HOME:-}" ]; then
  if [ -x /usr/libexec/java_home ] && /usr/libexec/java_home -v 21 >/dev/null 2>&1; then
    JAVA_HOME="$(/usr/libexec/java_home -v 21)"
  elif [ -d /opt/homebrew/opt/openjdk@21 ]; then
    JAVA_HOME=/opt/homebrew/opt/openjdk@21
  fi
  [ -n "${JAVA_HOME:-}" ] && export JAVA_HOME
fi

# Settings for this private run directory only: no onboarding screens, no pausing when the
# window loses focus, muted, windowed, fixed frame rate. Rewritten on every launch.
cat > "$RUN/options.txt" <<OPTIONS
version:3955
onboardAccessibility:false
pauseOnLostFocus:false
tutorialStep:none
skipMultiplayerWarning:true
joinedFirstServer:true
realmsNotifications:false
fullscreen:false
renderDistance:8
simulationDistance:5
maxFps:120
enableVsync:false
fov:0.0
guiScale:2
narrator:0
soundCategory_master:0.0
OPTIONS

export VIDYAGYM_BRIDGE_PORT="${VIDYAGYM_BRIDGE_PORT:-$PORT}"
echo "[launch] Minecraft 1.21.1 dev client, bridge port $VIDYAGYM_BRIDGE_PORT, window ${WIDTH}x${HEIGHT}, java ${JAVA_HOME:-default}"
exec "$HERE/gradlew" -p "$HERE" runClient --no-daemon --console=plain --args="--width $WIDTH --height $HEIGHT"
