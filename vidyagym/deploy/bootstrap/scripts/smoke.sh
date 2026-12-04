#!/usr/bin/env bash
# End-to-end GPU host smoke test (supports both GCP L4 VMs and Modal L4 gVisor sandboxes):
#   GCP L4:
#     1. nvidia-smi
#     2. GLX on DISPLAY=:0
#     3. Vulkan present (vkcube)
#     4. 64-bit Windows D3D11 under umu-run + GE-Proton + DXVK + vidyagym-capture
#     5. 32-bit Windows D3D11 under umu-run + GE-Proton + DXVK + vidyagym-capture
#     6. capture (non-blank orange window via xcap)
#     7. vidyagym doctor --json (proton launcher available)
#
#   Modal L4 (VG_MODAL_SANDBOX=1 / VG_X11_SHM_WSI=1):
#     1. nvidia-smi
#     2. xorg_60hz (headless Xorg dummy 60 Hz XRandR on DISPLAY=:99)
#     3. Vulkan present (vkcube on real NVIDIA GPU via VkLayer_vg_x11_shm)
#     4. 64-bit Windows D3D11 under umu-run (wine64 + DXVK) + vidyagym-capture
#     5. capture (non-blank orange window via xcap)
#     6. vidyagym doctor --json (proton launcher available)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "${HOME}/.vidyagym-infra/env.sh" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/.vidyagym-infra/env.sh"
fi

IS_MODAL="${VG_MODAL_SANDBOX:-0}"
if [ "${IS_MODAL}" = "1" ]; then
  export DISPLAY="${DISPLAY:-:99}"
else
  bash "${SCRIPT_DIR}/display.sh"
  export DISPLAY=":0"
fi

export PROTONPATH="${PROTONPATH:-${HOME}/proton/current}"
export VIDYAGYM_PROTON_PREFIXES="${VIDYAGYM_PROTON_PREFIXES:-${HOME}/.vidyagym/prefixes}"

SMOKE_DIR="${HOME}/.vidyagym-infra/smoke"
mkdir -p "${SMOKE_DIR}"

# Compile 64-bit (and 32-bit on non-Modal Linux VMs) D3D11 test binaries
if command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
  x86_64-w64-mingw32-gcc "${SCRIPT_DIR}/d3dtest.c" -o "${SMOKE_DIR}/d3d64.exe" -mwindows -ld3d11 -ldxgi -luuid
fi
if [ "${IS_MODAL}" != "1" ] && command -v i686-w64-mingw32-gcc >/dev/null 2>&1; then
  i686-w64-mingw32-gcc "${SCRIPT_DIR}/d3dtest.c" -o "${SMOKE_DIR}/d3d32.exe" -mwindows -ld3d11 -ldxgi -luuid -static-libgcc
fi

VENV_PY="${HOME}/vidyagym-venv/bin/python"
if [ ! -x "${VENV_PY}" ]; then
  echo "ERROR: ${VENV_PY} not found; run vidyagym.sh first" >&2
  exit 1
fi

"${VENV_PY}" - "${SMOKE_DIR}" "${IS_MODAL}" <<'PYEOF'
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

smoke_dir = Path(sys.argv[1])
is_modal = sys.argv[2] == "1"
checks: list[dict[str, Any]] = []


def record(name: str, ok: bool, detail: str) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[smoke] {status:4}  {name:18}  {detail}", flush=True)
    checks.append({"name": name, "ok": ok, "detail": detail})


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, check=False)


# 1. nvidia-smi
res = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
record(
    "nvidia_smi",
    res.returncode == 0 and bool(res.stdout.strip()),
    res.stdout.strip() or res.stderr.strip() or "nvidia-smi failed",
)

# 2. Display / GLX check
if is_modal:
    res = run_cmd(["xrandr", "--query"])
    import re

    mode_line = next((ln.strip() for ln in res.stdout.splitlines() if "*" in ln), "")
    hz_match = re.search(r"(\d+(?:\.\d+)?)\*", mode_line)
    hz = float(hz_match.group(1)) if hz_match else 0.0
    record(
        "xorg_60hz",
        res.returncode == 0 and bool(mode_line) and hz >= 30.0,
        mode_line or (res.stderr.strip() or "no active XRandR mode on :99"),
    )
else:
    res = run_cmd(["glxinfo", "-B"])
    renderer = ""
    for line in res.stdout.splitlines():
        if "OpenGL renderer string" in line:
            renderer = line.strip()
            break
    record(
        "glx",
        res.returncode == 0 and "NVIDIA" in renderer.upper(),
        renderer or (res.stderr.strip() or "NVIDIA GLX renderer not found"),
    )

# 3. Vulkan present (vkcube --c 60)
res = run_cmd(["vkcube", "--c", "60"], timeout=20)
vk_out = (res.stdout + "\n" + res.stderr).strip()
vk_gpu_line = next((ln.strip() for ln in vk_out.splitlines() if "Selected GPU" in ln), "")
vk_ok = res.returncode == 0 and "NVIDIA" in vk_gpu_line.upper()
record("vulkan", vk_ok, vk_gpu_line or vk_out[-240:] or f"vkcube exited {res.returncode}")

import vidyagym_capture  # noqa: E402

capture_verified = False
capture_verified_detail = "no window captured yet"


# 4 & 5. Proton/Wine + DXVK via umu-run + vidyagym-capture
def run_proton_d3d(bits: int) -> None:
    global capture_verified, capture_verified_detail
    check_name = f"proton_dxvk_{bits}"
    exe = smoke_dir / f"d3d{bits}.exe"
    if not exe.is_file():
        record(check_name, False, f"{exe} missing (mingw-w64 not installed?)")
        return

    pfx = Path(os.environ["VIDYAGYM_PROTON_PREFIXES"]) / f"smoke{bits}"
    dxvk_dir = smoke_dir / f"dxvk_{bits}"
    dxvk_dir.mkdir(parents=True, exist_ok=True)
    if not is_modal:
        pfx.mkdir(parents=True, exist_ok=True)
    log_path = smoke_dir / f"d3d{bits}.log"

    env = os.environ.copy()
    env.update(
        {
            "WINEPREFIX": str(pfx),
            "GAMEID": "0",
            "PROTONPATH": os.environ["PROTONPATH"],
            "DXVK_LOG_PATH": str(dxvk_dir),
            "DXVK_LOG_LEVEL": "info",
        }
    )

    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            ["umu-run", str(exe), "20"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )

    adapter_line = ""
    swapchain_ready = False
    captured_detail = ""
    captured_ok = False
    # First umu-run bootstraps steamrt on GCP; allow up to 240s.
    deadline = time.monotonic() + (90.0 if is_modal else 240.0)
    try:
        while time.monotonic() < deadline:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            dxgi_log = dxvk_dir / f"d3d{bits}_dxgi.log"
            d3d_log = dxvk_dir / f"d3d{bits}_d3d11.log"
            combined = text
            for extra_log in (dxgi_log, d3d_log):
                if extra_log.is_file():
                    combined += "\n" + extra_log.read_text(encoding="utf-8", errors="replace")
            if not adapter_line:
                for line in combined.splitlines():
                    if "Found device:" in line or "ADAPTER " in line or "Device :" in line:
                        adapter_line = line.strip()
                        break
            if "Presenter: Actual swapchain properties" in combined or "PRESENT_READY" in combined:
                swapchain_ready = True
            if swapchain_ready and not captured_ok:
                time.sleep(0.5)
                try:
                    wins = vidyagym_capture.windows()
                except Exception as exc:
                    captured_detail = f"vidyagym_capture.windows() error: {exc}"
                    wins = []
                for w in wins:
                    title = str(w.get("title", "")).lower()
                    if "d3dtest" in title and w.get("width", 0) >= 64 and w.get("height", 0) >= 64:
                        width, height, raw = vidyagym_capture.capture(w["id"])
                        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[..., :3]
                        nonzero = int(np.count_nonzero(rgb))
                        mean_rgb = [round(float(rgb[..., c].mean()), 1) for c in range(3)]
                        # d3dtest clears to warm orange (R~0.9, G~0.35-0.7, B~0.15)
                        captured_ok = nonzero > 0 and mean_rgb[0] > 100
                        captured_detail = f"captured {width}x{height} mean_rgb={mean_rgb}"
                        if captured_ok and not capture_verified:
                            capture_verified = True
                            capture_verified_detail = f"d3d{bits}: {captured_detail}"
                        break
                if captured_ok:
                    break
            if proc.poll() is not None:
                break
            time.sleep(1.0)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    text = log_path.read_text(encoding="utf-8", errors="replace")
    dxgi_log = dxvk_dir / f"d3d{bits}_dxgi.log"
    d3d_log = dxvk_dir / f"d3d{bits}_d3d11.log"
    combined = text
    for extra_log in (dxgi_log, d3d_log):
        if extra_log.is_file():
            combined += "\n" + extra_log.read_text(encoding="utf-8", errors="replace")
    if not adapter_line:
        for line in combined.splitlines():
            if "Found device:" in line or "ADAPTER " in line or "Device :" in line:
                adapter_line = line.strip()
                break
    if "Presenter: Actual swapchain properties" in combined or "PRESENT_READY" in combined:
        swapchain_ready = True

    dxvk_ok = "NVIDIA" in adapter_line.upper() and swapchain_ready
    if dxvk_ok and captured_ok:
        record(check_name, True, f"{adapter_line}; {captured_detail}")
    else:
        tail = " | ".join(line.strip() for line in text.splitlines()[-6:] if line.strip())
        record(
            check_name,
            False,
            f"adapter={adapter_line or 'none'}, swapchain={swapchain_ready}, capture={captured_detail or 'none'}, log_tail={tail[:240]}",
        )


run_proton_d3d(64)
if not is_modal:
    run_proton_d3d(32)
record("capture", capture_verified, capture_verified_detail)

# 6/7. vidyagym doctor --json
vidyagym_bin = str(Path(sys.executable).parent / "vidyagym")
res = run_cmd([vidyagym_bin, "doctor", "--json"])
if res.returncode == 0:
    try:
        doc = json.loads(res.stdout)
        proton_avail = bool(doc.get("launchers", {}).get("proton", {}).get("available"))
        ok = bool(doc.get("ok")) and proton_avail
        detail = (
            f"vidyagym={doc.get('vidyagym')} host_os={doc.get('host_os')} "
            f"proton={doc.get('launchers', {}).get('proton', {})}"
        )
        record("vidyagym_doctor", ok, detail)
    except Exception as exc:
        record("vidyagym_doctor", False, f"invalid JSON from vidyagym doctor: {exc}")
else:
    record("vidyagym_doctor", False, res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}")

summary = {"ok": all(c["ok"] for c in checks), "checks": checks}
print(f"VIDYAGYM_SMOKE_JSON={json.dumps(summary)}", flush=True)
sys.exit(0 if summary["ok"] else 1)
PYEOF
