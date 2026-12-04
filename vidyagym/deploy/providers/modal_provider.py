"""First-class Modal GPU provider with userspace Vulkan X11 SHM WSI + Wine64/DXVK/vkd3d-proton.

Modal GPU Sandboxes run under gVisor (`runtime="gvisor"`), which exposes full
NVIDIA Vulkan 1.4 rendering (`/dev/nvidia*`, `/dev/nvidiactl`, `/dev/nvidia-uvm`)
but omits `/dev/nvidia-modeset` and `/dev/dri`.

`ModalProvider` unlocks full hardware-accelerated Vulkan, 64-bit native Linux
games, and 64-bit Windows Direct3D 9/10/11/12 (via Wine64 + DXVK + vkd3d-proton)
on Modal GPUs by:
  1. Installing our userspace implicit Vulkan WSI layer (`VkLayer_vg_x11_shm`,
     built from `vidyagym.deploy/bootstrap/wsi/vg_wsi_x11.c`), which allocates real
     `DEVICE_LOCAL` GPU swapchain images and blits presented frames into X11 via
     MIT-SHM without touching `/dev/nvidia-modeset` or `/dev/dri`.
  2. Running headless 60 Hz `Xorg` with `xserver-xorg-video-dummy` + `fluxbox`
     (giving DXVK/DXGI a real 60 Hz XRandR mode instead of Xvfb's 0 Hz).
  3. Baking a pre-initialized 64-bit Wine + DXVK + vkd3d-proton prefix, an
     `umu-run` shim (so core `vidyagym`'s `ProtonLauncher` works unmodified),
     `vidyagym`, and `vidyagym-capture` into a cached Modal Image.
  4. Mounting a persistent Modal Volume at `/mnt/vidyagym` symlinked to
     `~/.local/share/Steam` so fetched Steam games are shared across sandboxes.
  5. Persisting active sandbox IDs in `~/.config/vidyagym-infra/modal-sandboxes.json`
     so `vg-infra up`, `status`, `smoke`, `serve`, `run`, `steam fetch`, and
     `down` work across CLI invocations.

Note: 32-bit x86 Windows binaries remain unsupported under gVisor; use
`SkyPilotProvider` on GCP L4 for 32-bit titles.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shlex
import shutil
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.bootstrap.render import stage_local_vidyagym
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import (
    CheckItem,
    CheckReport,
    ClusterInfo,
    ExecResult,
    JobResult,
    ProviderError,
)

WSI_DIR = Path(__file__).resolve().parent.parent / "bootstrap" / "wsi"
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "bootstrap" / "scripts"
DEFAULT_STATE_FILE = Path("~/.config/vidyagym-infra/modal-sandboxes.json")
DEFAULT_VOLUME_NAME = "vidyagym-steam-cache"
DXVK_VERSION = "2.6.1"
VKD3D_PROTON_VERSION = "2.14.1"

XORG_DUMMY_CONF = """Section "ServerFlags"
    Option "AutoAddDevices" "false"
    Option "DontVTSwitch" "true"
    Option "DontZap" "true"
EndSection

Section "Device"
    Identifier "DummyCard"
    Driver "dummy"
    VideoRam 256000
EndSection

Section "Monitor"
    Identifier "DummyMonitor"
    HorizSync 28.0-120.0
    VertRefresh 48.0-75.0
    Modeline "1920x1080_60.00" 148.50 1920 2008 2052 2200 1080 1084 1089 1125 +hsync +vsync
    Modeline "1280x720_60.00" 74.50 1280 1344 1472 1664 720 723 728 748 -hsync +vsync
EndSection

Section "Screen"
    Identifier "DummyScreen"
    Device "DummyCard"
    Monitor "DummyMonitor"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Modes "1920x1080_60.00" "1280x720_60.00"
    EndSubSection
EndSection
"""

GVISOR_PIPE2_SHIM_C = r"""#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

/* Modal gVisor rejects O_DIRECT on pipe2(2) with EINVAL, which trips Steam's
 * controllerxinput_linux.cpp assert. Retry without O_DIRECT when that happens.
 */
int pipe2(int pipefd[2], int flags) {
    static int (*real_pipe2)(int[2], int) = NULL;
    if (!real_pipe2) {
        real_pipe2 = dlsym(RTLD_NEXT, "pipe2");
    }
    int r = real_pipe2(pipefd, flags);
    if (r < 0 && errno == EINVAL && (flags & O_DIRECT)) {
        r = real_pipe2(pipefd, flags & ~O_DIRECT);
    }
    return r;
}
"""

STEAM_MODAL_SHIM_SH = r"""#!/usr/bin/env bash
# Modal gVisor wrapper for Valve's 64-bit Linux Steam client (`steamrt64/steam`).
# Runs natively without bubblewrap/pressure-vessel user namespaces and keeps
# Steam attached to PulseAudio's dummy null sink (never PULSE_SERVER=nonexistent).
set -euo pipefail
STEAM_ROOT="${HOME}/.local/share/Steam"
if [ ! -x "${STEAM_ROOT}/steamrt64/steam" ]; then
  echo "64-bit Steam client not installed in ${STEAM_ROOT}/steamrt64. Run 'vg-infra steam sync-offline <cluster>'." >&2
  exit 1
fi
unset PULSE_SERVER
export STEAM_STEAMRT_RECURSION_GUARD=1
export LD_LIBRARY_PATH="${STEAM_ROOT}/steamrt64:${STEAM_ROOT}/ubuntu12_64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/usr/local/lib/libvg_gvisor_pipe2.so${LD_PRELOAD:+:${LD_PRELOAD}}"
cd "${STEAM_ROOT}"
exec "${STEAM_ROOT}/steamrt64/steam" -cef-disable-sandbox "$@"
"""

UMU_SHIM_SH = r"""#!/usr/bin/env bash
# Modal gVisor shim for `umu-run`: invokes 64-bit Wine with pre-baked DXVK + vkd3d-proton
# without bubblewrap/pressure-vessel user namespaces, keeping `vidyagym.ProtonLauncher` unmodified.
set -euo pipefail
export WINEPREFIX="${WINEPREFIX:-/opt/wp64}"
export WINEARCH="win64"
export WINEESYNC=0
export WINEFSYNC=0
_VG_DXVK_OVERRIDES="winemenubuilder.exe,winedbg.exe,UnityCrashHandler64.exe,UnityCrashHandler32.exe=d;winhttp,version,d3d12,d3d12core,d3d11,d3d10core,d3d9,dxgi=n,b;mscoree,mshtml="
if [ -n "${WINEDLLOVERRIDES:-}" ]; then
  export WINEDLLOVERRIDES="${WINEDLLOVERRIDES};${_VG_DXVK_OVERRIDES}"
else
  export WINEDLLOVERRIDES="${_VG_DXVK_OVERRIDES}"
fi
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}"
export VG_X11_SHM_WSI="${VG_X11_SHM_WSI:-1}"

if [ ! -f "${WINEPREFIX}/system.reg" ]; then
  mkdir -p "$(dirname "${WINEPREFIX}")"
  cp -a /opt/wp64 "${WINEPREFIX}"
fi

exec /usr/lib/wine/wine64 "$@"
"""

MODAL_ENV_SH = r"""export DISPLAY=":99"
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
"""

MODAL_ENTRYPOINT_SH = r"""set -euo pipefail
mkdir -p /root/.fluxbox /root/.vidyagym-infra /root/.vidyagym/prefixes /root/.local/share /root/.steam /tmp/.X11-unix /tmp/runtime-root
chmod 1777 /tmp/.X11-unix
chmod 700 /tmp/runtime-root
export XDG_RUNTIME_DIR="/tmp/runtime-root"

# Link Steam library into the mounted persistent Modal Volume when available
if [ -d /mnt/vidyagym ]; then
  mkdir -p /mnt/vidyagym/Steam/steamapps/common
  if [ ! -L /root/.local/share/Steam ]; then
    rm -rf /root/.local/share/Steam
    ln -s /mnt/vidyagym/Steam /root/.local/share/Steam
  fi
  ln -sfn /mnt/vidyagym/Steam /root/.steam/steam
  ln -sfn /mnt/vidyagym/Steam /root/.steam/root
  ln -sfn /mnt/vidyagym/Steam/linux64 /root/.steam/sdk64
  ln -sfn /mnt/vidyagym/Steam/linux32 /root/.steam/sdk32
  ln -sfn /mnt/vidyagym/Steam/steamrt64 /root/.steam/bin64
  if [ -f /mnt/vidyagym/Steam/.vg_registry.vdf ] && [ ! -f /root/.steam/registry.vdf ]; then
    cp /mnt/vidyagym/Steam/.vg_registry.vdf /root/.steam/registry.vdf
    chmod 600 /root/.steam/registry.vdf
  fi
fi

cat >/root/.fluxbox/init <<'FBEOF'
session.screen0.toolbar.visible: false
session.screen0.workspaces: 1
session.screen0.windowPlacement: RowSmartPlacement
session.screen0.rootCommand:
FBEOF

cat >/root/.fluxbox/overlay <<'FBEOF'
background: flat
background.color: #111111
FBEOF

Xorg :99 -config /etc/X11/xorg-dummy.conf -noreset \
    +extension GLX +extension RANDR +extension RENDER \
    -logfile /tmp/xorg.log >/tmp/xorg_std.log 2>&1 &

for _ in $(seq 1 30); do
    if [ -S /tmp/.X11-unix/X99 ]; then break; fi
    sleep 0.2
done

export DISPLAY=:99
fluxbox >/tmp/fluxbox.log 2>&1 &
pulseaudio --start --exit-idle-time=-1 >/tmp/pa.log 2>&1 || true
pactl load-module module-null-sink sink_name=vg_null >/dev/null 2>&1 || true
/usr/lib/wine/wineserver64 -p >/dev/null 2>&1 || true

# Auto-start 64-bit Steam in Offline Mode if offline credentials + client are cached on volume
if [ -x /root/.local/share/Steam/steamrt64/steam ] \
   && [ -f /root/.local/share/Steam/local.vdf ] \
   && [ -f /root/.local/share/Steam/config/loginusers.vdf ]; then
  rm -f /root/.steam/steam.pid /root/.steam/starting \
        /root/.local/share/Steam/.crash \
        /root/.local/share/Steam/logs/steamui_login.txt
  nohup setsid /usr/local/bin/steam -noverifyfiles -nobootstrapupdate -silent -offline -no-browser -nofriendsui -nochatui >/tmp/steam-offline.log 2>&1 </dev/null &
  # Watchdog: on cold boot under gVisor, steamwebhelper can occasionally wedge at -steamid=0
  # (blocking SteamAPI_Init). Restart only actual steamwebhelper procs wedged at 0.
  (
    sleep 15
    for _ in $(seq 1 6); do
      if ps -eo comm=,args= | awk '$1 == "steamwebhelper" && $0 ~ /-steamid=[1-9][0-9]*/ {found=1} END {exit !found}'; then
        break
      fi
      pids=$(ps -eo pid=,comm=,args= | awk '$2 == "steamwebhelper" && $0 ~ /-steamid=0([[:space:]]|$)/ {print $1}')
      if [ -n "$pids" ]; then
        kill -9 $pids 2>/dev/null || true
      fi
      sleep 10
    done
  ) >/tmp/steam-watchdog.log 2>&1 &
fi

exec sleep infinity
"""


def _import_modal() -> Any:
    try:
        import modal
    except ImportError as exc:
        raise ProviderError(
            "Modal SDK is not installed. Install with: `uv sync --extra modal`"
        ) from exc
    return modal


def _remote_shell_path(path: str) -> str:
    """Safely quote a remote path while preserving leading `~/` expansion."""

    cleaned = path.rstrip("/") or "/"
    if cleaned == "~":
        return '"$HOME"'
    if cleaned.startswith("~/"):
        return f'"$HOME"/{shlex.quote(cleaned[2:])}'
    return shlex.quote(cleaned)


def _normalize_modal_gpu(accelerators: str | None) -> str | None:
    """Convert SkyPilot-style `L4:1` accelerator strings to Modal GPU specs (`L4`)."""

    if not accelerators:
        return None
    clean = accelerators.strip()
    if clean.lower() in {"none", "cpu"}:
        return None
    if ":" in clean:
        gpu_type, count = clean.split(":", 1)
        return gpu_type if count.strip() == "1" else clean
    return clean


def build_modal_gpu_image(
    modal: Any,
    spec: ClusterSpec | None = None,
    *,
    staged_vidyagym_dir: Path | None = None,
    include_wine_dxvk: bool = True,
    dxvk_version: str = DXVK_VERSION,
    vkd3d_version: str = VKD3D_PROTON_VERSION,
) -> Any:
    """Build the cached Modal Image with WSI layer, 60 Hz Xorg dummy, Wine64+DXVK/vkd3d, and vidyagym."""

    wsi_c = WSI_DIR / "vg_wsi_x11.c"
    wsi_json = WSI_DIR / "VkLayer_vg_x11_shm.json"
    if not wsi_c.is_file() or not wsi_json.is_file():
        raise ProviderError(f"Missing WSI layer sources under {WSI_DIR}")

    apt_pkgs = [
        "build-essential",
        "gcc",
        "curl",
        "ca-certificates",
        "git",
        "unzip",
        "zstd",
        "pkg-config",
        "libvulkan-dev",
        "libvulkan1",
        "vulkan-tools",
        "libxcb1-dev",
        "libxcb-shm0-dev",
        "libxcb-randr0-dev",
        "libx11-dev",
        "libx11-xcb-dev",
        "xserver-xorg-core",
        "xserver-xorg-video-dummy",
        "x11-xserver-utils",
        "x11-utils",
        "fluxbox",
        "pulseaudio",
        "pulseaudio-utils",
        "mesa-utils",
        "libgl1",
        "libegl1",
        "libgles2",
        "libwayland-dev",
        "libgbm-dev",
        "libdrm-dev",
        "libegl-dev",
        "libgl-dev",
        "libpipewire-0.3-dev",
        "libclang-dev",
        "imagemagick",
        "lsof",
        "xdotool",
        "libgtk2.0-0t64",
        "libxcb-res0",
        "libopenal1",
        "libnm0",
        "libibus-1.0-5",
        "libnss3",
        "libnspr4",
        "libasound2t64",
        "libatk1.0-0t64",
        "libatk-bridge2.0-0t64",
        "libcups2t64",
        "libxkbcommon0",
        "libxtst6",
        "libfreetype6",
    ]
    if include_wine_dxvk:
        apt_pkgs.extend(["wine64", "mingw-w64"])

    image = (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
        .env(
            {
                "DEBIAN_FRONTEND": "noninteractive",
                "NVIDIA_DRIVER_CAPABILITIES": "all",
                "DISPLAY": ":99",
                "XDG_RUNTIME_DIR": "/tmp/runtime-root",
                "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
                "VG_X11_SHM_WSI": "1",
                "VG_MODAL_SANDBOX": "1",
                "VIDYAGYM_STEAM_OFFLINE": "1",
                "WINEPREFIX": "/opt/wp64",
                "WINEARCH": "win64",
                "WINEESYNC": "0",
                "WINEFSYNC": "0",
                "WINEDLLOVERRIDES": "winemenubuilder.exe=d;d3d12,d3d12core,d3d11,d3d10core,d3d9,dxgi=n,b;mscoree,mshtml=",
                "VIDYAGYM_UMU_RUN": "/usr/local/bin/umu-run",
                "VIDYAGYM_PROTON_PREFIXES": "/root/.vidyagym/prefixes",
            }
        )
        .apt_install(*apt_pkgs)
        .pip_install("pillow", "uv")
        .add_local_file(str(wsi_c), "/usr/local/src/vg_wsi_x11.c", copy=True)
        .add_local_file(
            str(wsi_json),
            "/etc/vulkan/implicit_layer.d/VkLayer_vg_x11_shm.json",
            copy=True,
        )
        .run_commands(
            "gcc -O3 -shared -fPIC -Wall -Wextra /usr/local/src/vg_wsi_x11.c "
            "-o /usr/local/lib/libVkLayer_vg_x11_shm.so "
            "-lxcb -lxcb-shm -lX11 -lX11-xcb -lpthread -ldl",
            f"printf '%s' {shlex.quote(base64.b64encode(GVISOR_PIPE2_SHIM_C.encode()).decode())} "
            "| base64 -d >/usr/local/src/vg_gvisor_pipe2.c "
            "&& gcc -O2 -shared -fPIC /usr/local/src/vg_gvisor_pipe2.c "
            "-o /usr/local/lib/libvg_gvisor_pipe2.so -ldl",
            f"printf '%s' {shlex.quote(base64.b64encode(XORG_DUMMY_CONF.encode()).decode())} "
            "| base64 -d >/etc/X11/xorg-dummy.conf",
            f"printf '%s' {shlex.quote(base64.b64encode(UMU_SHIM_SH.encode()).decode())} "
            "| base64 -d >/usr/local/bin/umu-run && chmod +x /usr/local/bin/umu-run",
            f"printf '%s' {shlex.quote(base64.b64encode(STEAM_MODAL_SHIM_SH.encode()).decode())} "
            "| base64 -d >/usr/local/bin/steam && chmod +x /usr/local/bin/steam",
            f"mkdir -p /root/.vidyagym-infra /tmp/runtime-root && chmod 700 /tmp/runtime-root "
            f"&& printf '%s' {shlex.quote(base64.b64encode(MODAL_ENV_SH.encode()).decode())} "
            "| base64 -d >/root/.vidyagym-infra/env.sh",
        )
    )

    if include_wine_dxvk:
        dxvk_url = (
            f"https://github.com/doitsujin/dxvk/releases/download/"
            f"v{dxvk_version}/dxvk-{dxvk_version}.tar.gz"
        )
        vkd3d_url = (
            f"https://github.com/HansKristian-Work/vkd3d-proton/releases/download/"
            f"v{vkd3d_version}/vkd3d-proton-{vkd3d_version}.tar.zst"
        )
        image = image.run_commands(
            f"curl -fsSL {dxvk_url} -o /opt/dxvk.tar.gz "
            f"&& tar -xzf /opt/dxvk.tar.gz -C /opt && rm /opt/dxvk.tar.gz",
            f"curl -fsSL {vkd3d_url} -o /opt/vkd3d.tar.zst "
            f"&& tar --zstd -xf /opt/vkd3d.tar.zst -C /opt && rm /opt/vkd3d.tar.zst",
            "WINEPREFIX=/opt/wp64 WINEARCH=win64 WINEESYNC=0 WINEFSYNC=0 "
            "WINEDLLOVERRIDES=mscoree,mshtml= WINEDEBUG=-all "
            "/usr/lib/wine/wine64 wineboot --init && sleep 5 && wineserver -k || true",
            f"cp /opt/dxvk-{dxvk_version}/x64/*.dll /opt/wp64/drive_c/windows/system32/",
            f"cp /opt/vkd3d-proton-{vkd3d_version}/x64/*.dll /opt/wp64/drive_c/windows/system32/",
        )

    # Install core `vidyagym` + `vidyagym-capture` into `/root/vidyagym-venv`
    vg_cfg = spec.bootstrap.vidyagym if spec is not None else None
    install_capture = vg_cfg.install_capture if vg_cfg is not None else True

    if staged_vidyagym_dir is not None and (staged_vidyagym_dir / "pyproject.toml").is_file():
        image = image.add_local_dir(str(staged_vidyagym_dir), "/root/vidyagym-src", copy=True)
        install_cmds = [
            "uv venv --seed --python 3.11 /root/vidyagym-venv",
            'CC=gcc LDSHARED="gcc -shared" uv pip install --python /root/vidyagym-venv/bin/python -e /root/vidyagym-src hatchling pytest pillow',
            "ln -sf /root/vidyagym-venv/bin/vidyagym /usr/local/bin/vidyagym",
        ]
        if install_capture and (staged_vidyagym_dir / "capture" / "Cargo.toml").is_file():
            install_cmds.append(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
                "&& export PATH=\"$HOME/.cargo/bin:$PATH\" "
                "&& uv pip install --python /root/vidyagym-venv/bin/python /root/vidyagym-src/capture"
            )
        image = image.run_commands(*install_cmds)
    elif vg_cfg is not None and vg_cfg.mode in {"git", "pypi"}:
        pkg_spec = vg_cfg.git_url if vg_cfg.mode == "git" else vg_cfg.spec
        install_cmds = [
            "uv venv --seed --python 3.11 /root/vidyagym-venv",
            f'CC=gcc LDSHARED="gcc -shared" uv pip install --python /root/vidyagym-venv/bin/python {shlex.quote(pkg_spec)} hatchling pytest pillow',
            "ln -sf /root/vidyagym-venv/bin/vidyagym /usr/local/bin/vidyagym",
        ]
        if install_capture:
            install_cmds.append(
                "uv pip install --python /root/vidyagym-venv/bin/python vidyagym-capture || true"
            )
        image = image.run_commands(*install_cmds)

    # Preload Ubuntu 24.04's system libfreetype6 AFTER apt_install/builds so native Linux
    # Steam/Source 2 games (e.g. CS2) whose bundled older libfreetype.so.6 lacks
    # FT_Get_Color_Glyph_Layer do not deadlock when dlopening system libharfbuzz.so.0.
    image = image.env({"LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libfreetype.so.6"})

    return image


class ModalProvider:
    """First-class `ClusterProvider` backed by Modal GPU Sandboxes with Vulkan X11 SHM WSI."""

    def __init__(
        self,
        *,
        app_name: str = "vidyagym-infra",
        state_file: Path | None = None,
        volume_name: str | None = DEFAULT_VOLUME_NAME,
    ) -> None:
        self.app_name = app_name
        self.state_file = (state_file or DEFAULT_STATE_FILE).expanduser()
        self.volume_name = volume_name
        self._sandboxes: dict[str, Any] = {}

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_state(self, state: dict[str, dict[str, Any]]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        if os.name == "posix":
            os.chmod(self.state_file, 0o600)

    def has_sandbox(self, name: str) -> bool:
        """Return True if `name` is tracked in local Modal sandbox state."""

        return name in self._sandboxes or name in self._load_state()

    def _resolve_sandbox(self, name: str) -> Any:
        if name in self._sandboxes:
            return self._sandboxes[name]
        entry = self._load_state().get(name)
        if not entry or not entry.get("object_id"):
            raise ProviderError(
                f"No Modal sandbox tracked under name {name!r}. "
                "Start one with `vg-infra up --provider modal --name ...`."
            )
        modal = _import_modal()
        sb = modal.Sandbox.from_id(entry["object_id"])
        self._sandboxes[name] = sb
        return sb

    def check(self, project: str | None = None) -> CheckReport:
        checks: list[CheckItem] = []
        try:
            modal = _import_modal()
            checks.append(
                CheckItem(
                    name="modal_sdk",
                    ok=True,
                    detail=f"modal {getattr(modal, '__version__', 'installed')}",
                )
            )
        except ProviderError as exc:
            checks.append(
                CheckItem(
                    name="modal_sdk",
                    ok=False,
                    detail=str(exc),
                    fix="uv sync --extra modal && modal token new",
                )
            )

        modal_bin = shutil.which("modal")
        token_file = Path.home() / ".modal.toml"
        checks.append(
            CheckItem(
                name="modal_auth",
                ok=token_file.is_file(),
                detail=f"{token_file} present" if token_file.is_file() else "no ~/.modal.toml token",
                fix="modal token new" if modal_bin else "uv run modal token new",
            )
        )
        wsi_ok = (WSI_DIR / "vg_wsi_x11.c").is_file() and (WSI_DIR / "VkLayer_vg_x11_shm.json").is_file()
        checks.append(
            CheckItem(
                name="vulkan_x11_shm_wsi",
                ok=wsi_ok,
                detail="vg_wsi_x11.c + manifest present" if wsi_ok else "missing WSI layer sources",
            )
        )
        return CheckReport(checks=checks)

    def up(
        self,
        spec: ClusterSpec,
        *,
        no_setup: bool = False,
        encrypted_ports: Sequence[int] = (8765,),
        unencrypted_ports: Sequence[int] = (),
        volume_name: str | None = None,
    ) -> ClusterInfo:
        modal = _import_modal()
        app = modal.App.lookup(self.app_name, create_if_missing=True)

        gpu_arg = _normalize_modal_gpu(spec.accelerators)
        timeout_s = max(300, spec.autostop.idle_minutes * 60)
        vol_name = volume_name if volume_name is not None else self.volume_name

        # Stage local vidyagym source cleanly if configured so the Modal image bakes it in.
        tmp_stage: tempfile.TemporaryDirectory[str] | None = None
        staged_vg: Path | None = None
        try:
            if not no_setup and spec.bootstrap.vidyagym.mode == "local":
                local_path = spec.bootstrap.vidyagym.path.expanduser().resolve()
                if (local_path / "pyproject.toml").is_file():
                    tmp_stage = tempfile.TemporaryDirectory(prefix="vg-modal-src-")
                    staged_vg = stage_local_vidyagym(local_path, Path(tmp_stage.name) / "vidyagym")

            image = (
                modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
                if no_setup
                else build_modal_gpu_image(modal, spec, staged_vidyagym_dir=staged_vg)
            )

            create_kwargs: dict[str, Any] = {
                "app": app,
                "image": image,
                "gpu": gpu_arg,
                "timeout": timeout_s,
            }
            if encrypted_ports:
                create_kwargs["encrypted_ports"] = list(encrypted_ports)
            if unencrypted_ports:
                create_kwargs["unencrypted_ports"] = list(unencrypted_ports)
            if vol_name:
                vol = modal.Volume.from_name(vol_name, create_if_missing=True)
                create_kwargs["volumes"] = {"/mnt/vidyagym": vol}

            sandbox = modal.Sandbox.create(
                "bash",
                "-lc",
                MODAL_ENTRYPOINT_SH,
                **create_kwargs,
            )
        finally:
            if tmp_stage is not None:
                tmp_stage.cleanup()

        obj_id = getattr(sandbox, "object_id", None)
        self._sandboxes[spec.name] = sandbox

        state = self._load_state()
        state[spec.name] = {
            "object_id": obj_id,
            "gpu": gpu_arg or "CPU",
            "autostop_minutes": spec.autostop.idle_minutes,
            "volume": vol_name,
            "encrypted_ports": list(encrypted_ports),
            "unencrypted_ports": list(unencrypted_ports),
        }
        self._save_state(state)

        return ClusterInfo(
            name=spec.name,
            status="UP",
            cloud="Modal",
            accelerators=gpu_arg or "CPU",
            autostop_minutes=spec.autostop.idle_minutes,
            to_down=True,
            resources=f"Modal Sandbox ({gpu_arg or 'CPU'}, Xorg 60Hz + VkLayer_vg_x11_shm)",
            cloud_instance_name=obj_id,
        )

    def tunnels(self, name: str, *, timeout: int = 30) -> dict[int, Any]:
        """Return active Modal tunnel descriptors (`{port: Tunnel}`)."""

        sb = self._resolve_sandbox(name)
        return dict(sb.tunnels(timeout=timeout))

    def down(self, name: str) -> None:
        sb = self._resolve_sandbox(name)
        sb.terminate()
        self._sandboxes.pop(name, None)
        state = self._load_state()
        if name in state:
            state.pop(name, None)
            self._save_state(state)

    def status(self, name: str | None = None, *, refresh: bool = True) -> list[ClusterInfo]:
        state = self._load_state()
        names = [name] if name else sorted(set(state) | set(self._sandboxes))
        out: list[ClusterInfo] = []
        for n in names:
            try:
                sb = self._resolve_sandbox(n)
                poll = sb.poll()
                meta = state.get(n, {})
                out.append(
                    ClusterInfo(
                        name=n,
                        status="UP" if poll is None else "STOPPED",
                        cloud="Modal",
                        accelerators=meta.get("gpu"),
                        autostop_minutes=meta.get("autostop_minutes"),
                        to_down=True,
                        resources=f"Modal ({meta.get('gpu', 'CPU')}, vol={meta.get('volume') or 'none'})",
                        cloud_instance_name=getattr(sb, "object_id", meta.get("object_id")),
                    )
                )
            except Exception:
                continue
        return out

    def exec(
        self,
        name: str,
        command: str,
        *,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        sb = self._resolve_sandbox(name)
        merged_env = {
            "DISPLAY": ":99",
            "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "VG_X11_SHM_WSI": "1",
            "VG_MODAL_SANDBOX": "1",
            **(env or {}),
        }
        proc = sb.exec("bash", "-lc", command, env=merged_env)
        stdout = proc.stdout.read()
        stderr = proc.stderr.read()
        rc = proc.wait()
        return ExecResult(returncode=int(rc), stdout=str(stdout), stderr=str(stderr))

    def launch_job(
        self,
        name: str,
        script: str,
        *,
        workdir: Path | None = None,
        env: dict[str, str] | None = None,
        file_mounts: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> JobResult:
        remote_wd: str | None = None
        if workdir is not None:
            remote_wd = f"/tmp/vg-job-{os.getpid()}-{int.from_bytes(os.urandom(3), 'big'):x}"
            self.rsync(name, str(workdir), remote_wd, direction="up")

        if file_mounts:
            for remote_dst, local_src in file_mounts.items():
                self.rsync(name, local_src, remote_dst, direction="up")

        full_script = f"cd {shlex.quote(remote_wd)}\n{script}" if remote_wd else script
        sb = self._resolve_sandbox(name)
        merged_env = {
            "DISPLAY": ":99",
            "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "VG_X11_SHM_WSI": "1",
            "VG_MODAL_SANDBOX": "1",
            **(env or {}),
        }
        proc = sb.exec("bash", "-lc", full_script, env=merged_env)
        chunks: list[str] = []
        for line in proc.stdout:
            if capture_output:
                chunks.append(line)
            else:
                print(line, end="", flush=True)
        err = proc.stderr.read()
        if err:
            if capture_output:
                chunks.append(err)
            else:
                print(err, end="", flush=True)
        rc = int(proc.wait())
        if remote_wd:
            self.exec(name, f"rm -rf {shlex.quote(remote_wd)}")
        return JobResult(
            job_id=None,
            status="SUCCEEDED" if rc == 0 else "FAILED",
            output="".join(chunks) if capture_output else "",
            exit_code=rc,
        )

    def rsync(
        self,
        name: str,
        src: str,
        dst: str,
        *,
        direction: Literal["up", "down"],
        excludes: Sequence[str] = (),
    ) -> None:
        """Transfer files or directories to/from a Modal Sandbox over tar-via-exec (no SSH needed)."""

        sb = self._resolve_sandbox(name)
        exclude_set = {e.rstrip("/") for e in excludes}

        if direction == "up":
            src_path = Path(src).expanduser().resolve()
            if not src_path.exists():
                raise ProviderError(f"Local source path does not exist: {src_path}")

            # Handle single-file upload cleanly (e.g. DepotDownloader.config, appmanifest_*.acf)
            if src_path.is_file():
                dst_clean = dst.rstrip("/")
                dst_dir = str(Path(dst_clean).parent)
                dst_name = Path(dst_clean).name
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                    tf.add(src_path, arcname=dst_name)
                q_dir = _remote_shell_path(dst_dir)
                proc = sb.exec(
                    "bash",
                    "-lc",
                    f"mkdir -p {q_dir} && tar -xzf - -C {q_dir}",
                )
                proc.stdin.write(buf.getvalue())
                proc.stdin.write_eof()
                proc.stdin.drain()
                rc = int(proc.wait())
                if rc != 0:
                    raise ProviderError(
                        f"Modal file upload to {dst} failed (exit {rc}): {proc.stderr.read()}"
                    )
                return

            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:

                def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                    parts = Path(ti.name).parts
                    if any(p in exclude_set for p in parts):
                        return None
                    return ti

                for child in src_path.iterdir():
                    if child.name in exclude_set:
                        continue
                    tf.add(child, arcname=child.name, filter=_filter)

            q_dst = _remote_shell_path(dst)
            proc = sb.exec(
                "bash",
                "-lc",
                f"mkdir -p {q_dst} && tar -xzf - -C {q_dst}",
            )
            proc.stdin.write(buf.getvalue())
            proc.stdin.write_eof()
            proc.stdin.drain()
            rc = int(proc.wait())
            if rc != 0:
                raise ProviderError(
                    f"Modal dir upload to {dst} failed (exit {rc}): {proc.stderr.read()}"
                )
            return

        # direction == "down": handle both single remote file and directory cleanly
        local_dst = Path(dst).expanduser().resolve()
        q_src = _remote_shell_path(src)
        probe = sb.exec(
            "bash",
            "-lc",
            f"if [ -f {q_src} ]; then echo FILE; elif [ -d {q_src} ]; then echo DIR; else echo MISSING; fi",
        )
        kind = probe.stdout.read().strip()
        probe.wait()
        if kind == "MISSING":
            raise ProviderError(f"Remote path does not exist on {name!r}: {src}")
        if kind == "FILE":
            proc = sb.exec("bash", "-lc", f"base64 -w0 {q_src}")
            b64_payload = proc.stdout.read().strip()
            err = proc.stderr.read()
            rc = int(proc.wait())
            if rc != 0:
                raise ProviderError(f"Modal file download from {src} failed (exit {rc}): {err}")
            target = local_dst / Path(src).name if local_dst.is_dir() else local_dst
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64_payload) if b64_payload else b"")
            return

        local_dst.mkdir(parents=True, exist_ok=True)
        proc = sb.exec(
            "bash",
            "-lc",
            f"tar -czf - -C {q_src} . | base64 -w0",
        )
        b64_payload = proc.stdout.read().strip()
        err = proc.stderr.read()
        rc = int(proc.wait())
        if rc != 0:
            raise ProviderError(f"Modal download from {src} failed (exit {rc}): {err}")
        if not b64_payload:
            return
        raw = base64.b64decode(b64_payload)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            tf.extractall(local_dst)

    def ssh_target(self, name: str) -> str:
        raise ProviderError("Modal sandboxes do not expose direct SSH; use `exec()` or `tunnels()` instead.")

    def set_autostop(self, name: str, idle_minutes: int, *, down: bool = True) -> None:
        raise ProviderError(
            "Modal sandbox timeout is fixed at creation time via `ClusterSpec.autostop.idle_minutes`."
        )
