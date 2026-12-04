#!/usr/bin/env bash
# Idempotently start headless Xorg :0, fluxbox window manager, and a dummy PulseAudio sink.
set -euxo pipefail

export DISPLAY=":0"
DISPLAY_RESOLUTION="${DISPLAY_RESOLUTION:-1920x1080}"

# 1. Start Xorg :0 backed by NVIDIA GPU
if ! pgrep -x Xorg >/dev/null 2>&1; then
  sudo sh -c 'nohup Xorg :0 -noreset >/tmp/xorg.log 2>&1 </dev/null &'
fi

for _ in $(seq 1 20); do
  if [ -S /tmp/.X11-unix/X0 ]; then
    break
  fi
  sleep 1
done

if [ ! -S /tmp/.X11-unix/X0 ]; then
  echo "ERROR: Xorg :0 failed to start" >&2
  cat /tmp/xorg.log >&2 || true
  exit 1
fi

sudo chmod a+rw /tmp/.X11-unix/X0 || true
xhost +local: >/dev/null 2>&1 || sudo env DISPLAY=:0 xhost +local:

# Verify X11 responds
xdpyinfo >/dev/null

# Align primary connected output to DISPLAY_RESOLUTION at +0+0 if available
primary_out=$(xrandr --query 2>/dev/null | awk '/ connected/{print $1; exit}' || true)
if [ -n "${primary_out}" ]; then
  xrandr --output "${primary_out}" --mode "${DISPLAY_RESOLUTION}" --pos 0x0 >/dev/null 2>&1 || true
fi

# 2. Start lightweight window manager (fluxbox) with no toolbar and no fbsetbg wallpaper popup
mkdir -p "${HOME}/.fluxbox"
cat > "${HOME}/.fluxbox/overlay" <<'EOF'
background: none
EOF
cat > "${HOME}/.fluxbox/init" <<EOF
session.screen0.toolbar.visible: false
session.screen0.rootCommand: true
session.styleOverlay: ${HOME}/.fluxbox/overlay
EOF

if ! pgrep -x fluxbox >/dev/null 2>&1; then
  setsid -f fluxbox >/tmp/fluxbox.log 2>&1 </dev/null
  sleep 1
fi

# 3. Start PulseAudio with a dummy null sink so games never stall waiting for audio
if ! pulseaudio --check >/dev/null 2>&1; then
  pulseaudio --start --exit-idle-time=-1 --daemonize=yes || true
  sleep 1
fi

if command -v pactl >/dev/null 2>&1 && pulseaudio --check >/dev/null 2>&1; then
  if ! pactl list short sinks 2>/dev/null | grep -q 'vidyagym_null'; then
    pactl load-module module-null-sink \
      sink_name=vidyagym_null \
      sink_properties=device.description=VidyaGymNull >/dev/null || true
  fi
  pactl set-default-sink vidyagym_null >/dev/null 2>&1 || true
fi

echo "Display :0 (${DISPLAY_RESOLUTION}), fluxbox, and dummy audio sink are ready."
