export DISPLAY=":99"
mkdir -p /tmp/runtime-root 2>/dev/null && chmod 700 /tmp/runtime-root 2>/dev/null || true
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-root}"
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export VG_X11_SHM_WSI="1"
export VG_MODAL_SANDBOX="1"
export VIDYAGYM_STEAM_OFFLINE="1"
export WINEPREFIX="${WINEPREFIX:-/opt/wp64}"
export WINEARCH="win64"
export WINEESYNC=0
export WINEFSYNC=0
export VIDYAGYM_UMU_RUN="/usr/local/bin/umu-run"
export VIDYAGYM_PROTON_PREFIXES="${HOME}/.vidyagym/prefixes"
if [ -f /usr/lib/x86_64-linux-gnu/libfreetype.so.6 ]; then
  case ":${LD_PRELOAD:-}:" in
    *":/usr/lib/x86_64-linux-gnu/libfreetype.so.6:"*) ;;
    *) export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libfreetype.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" ;;
  esac
fi
export PATH="${HOME}/vidyagym-venv/bin:${HOME}/.local/bin:${PATH}"
