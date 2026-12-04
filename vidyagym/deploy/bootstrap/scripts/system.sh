#!/usr/bin/env bash
# Install system packages, i386 architecture, NVIDIA driver, headless Xorg config,
# openbox WM, PulseAudio dummy sink tooling, and vidyagym-capture (xcap) build deps.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

NVIDIA_DRIVER_VERSION="${NVIDIA_DRIVER_VERSION:-580}"
DISPLAY_RESOLUTION="${DISPLAY_RESOLUTION:-1920x1080}"
INSTALL_SMOKE_DEPS="${INSTALL_SMOKE_DEPS:-1}"

sudo dpkg --add-architecture i386
sudo apt-get update

PACKAGES=(
  "nvidia-driver-${NVIDIA_DRIVER_VERSION}"
  "libnvidia-gl-${NVIDIA_DRIVER_VERSION}:i386"
  libvulkan1
  libvulkan1:i386
  libgl1:i386
  lib32gcc-s1
  xserver-xorg-core
  x11-utils
  x11-xserver-utils
  xinit
  fluxbox
  pulseaudio
  pulseaudio-utils
  vulkan-tools
  mesa-utils
  pciutils
  curl
  ca-certificates
  xz-utils
  file
  git
  rsync
  build-essential
  pkg-config
  libclang-dev
  libxcb1-dev
  libxcb-randr0-dev
  libxcb-shm0-dev
  libdbus-1-dev
  libpipewire-0.3-dev
  libwayland-dev
  libgbm-dev
  libdrm-dev
  libegl-dev
  libgl-dev
)

if [ "${INSTALL_SMOKE_DEPS}" = "1" ]; then
  PACKAGES+=(mingw-w64 imagemagick)
fi

sudo apt-get install -y --no-install-recommends "${PACKAGES[@]}"

# Allow pressure-vessel / bwrap (used by umu-launcher / steamrt4) to create user namespaces on Ubuntu 24.04
if sysctl -n kernel.apparmor_restrict_unprivileged_userns >/dev/null 2>&1; then
  echo 'kernel.apparmor_restrict_unprivileged_userns = 0' | sudo tee /etc/sysctl.d/99-vidyagym-userns.conf >/dev/null
  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
fi

sudo modprobe nvidia || true
sudo modprobe nvidia_modeset || true
sudo modprobe nvidia_drm || true
sudo modprobe nvidia_uvm || true
sudo udevadm settle || true
for _ in $(seq 1 15); do
  if nvidia-smi >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
nvidia-smi

# Configure headless Xorg on the GPU.
# IMPORTANT: Do NOT pass --use-display-device=None; NVIDIA rejects it on L4 with virtual screens.
bus=$(nvidia-xconfig --query-gpu-info | awk '/PCI BusID/ {print $4; exit}')
if [ -z "${bus}" ]; then
  echo "ERROR: could not detect NVIDIA PCI BusID via nvidia-xconfig" >&2
  exit 1
fi
sudo nvidia-xconfig \
  --allow-empty-initial-configuration \
  --virtual="${DISPLAY_RESOLUTION}" \
  --busid="${bus}" \
  -o /etc/X11/xorg.conf
