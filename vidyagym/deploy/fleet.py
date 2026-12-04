"""Phase 3: Multi-instance per GPU pools and multi-VM SkyPilot managed spot fan-out."""

from __future__ import annotations

import json
import shlex
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vidyagym.deploy.bootstrap.render import (
    REMOTE_BOOTSTRAP_DIR,
    resources_dict,
    stage_bootstrap,
)
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import ClusterProvider, ProviderError


class FleetError(RuntimeError):
    """Raised when a multi-instance pool or multi-VM managed rollout fails."""


class InstanceSlot(BaseModel):
    """Isolated runtime coordinates for one game/env instance on a shared GPU VM."""

    index: int
    display: str
    bridge_port: int
    wine_prefix: str
    state_dir: str
    log_path: str


class GpuPoolSpec(BaseModel):
    """Configuration for running `N` isolated instances on one GPU host."""

    pool_name: str = "default"
    instances: int = Field(default=2, ge=1, le=16)
    base_display: int = Field(default=0, ge=0)
    base_port: int = Field(default=7800, ge=1024, le=60000)
    command_template: str = Field(
        description=(
            "Shell command run per slot; supports {slot}, {display}, {port}, "
            "{wine_prefix}, {state_dir} placeholders."
        )
    )
    workdir: str | None = None
    max_restarts: int = Field(default=3, ge=0)
    health_check_interval_s: float = Field(default=5.0, gt=0.5)
    check_bridge_port: bool = False

    def build_slots(self) -> list[InstanceSlot]:
        slots: list[InstanceSlot] = []
        for idx in range(self.instances):
            disp = f":{self.base_display + idx}"
            port = self.base_port + idx
            slots.append(
                InstanceSlot(
                    index=idx,
                    display=disp,
                    bridge_port=port,
                    wine_prefix=f"~/.vidyagym/prefixes/pool-{self.pool_name}-slot-{idx}",
                    state_dir=f"~/.vidyagym/pools/{self.pool_name}/slot-{idx}",
                    log_path=f"~/.vidyagym-infra/fleet/{self.pool_name}-slot-{idx}.log",
                )
            )
        return slots


class SlotStatus(BaseModel):
    """Live health snapshot of one GPU pool slot."""

    index: int
    display: str
    bridge_port: int
    pid: int | None = None
    alive: bool = False
    port_open: bool = False
    restarts: int = 0
    last_exit_code: int | None = None


class GpuPoolStatus(BaseModel):
    """Aggregate status of a multi-instance GPU pool."""

    pool_name: str
    supervisor_pid: int | None = None
    running: bool = False
    slots: list[SlotStatus] = Field(default_factory=list)


def render_pool_supervisor_script(spec: GpuPoolSpec) -> str:
    """Render a self-contained Python supervisor that manages `N` isolated GPU slots on a VM."""

    slots_json = json.dumps([s.model_dump(mode="json") for s in spec.build_slots()])
    cfg_json = json.dumps(
        {
            "pool_name": spec.pool_name,
            "command_template": spec.command_template,
            "workdir": spec.workdir,
            "max_restarts": spec.max_restarts,
            "health_check_interval_s": spec.health_check_interval_s,
            "check_bridge_port": spec.check_bridge_port,
        }
    )

    return f'''#!/usr/bin/env python3
"""Auto-generated VidyaGym multi-instance GPU slot supervisor for pool {spec.pool_name!r}."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

CONFIG = json.loads({cfg_json!r})
SLOTS = json.loads({slots_json!r})
FLEET_DIR = Path.home() / ".vidyagym-infra" / "fleet"
STATUS_PATH = FLEET_DIR / f"{{CONFIG['pool_name']}}.status.json"
PID_PATH = FLEET_DIR / f"{{CONFIG['pool_name']}}.pid"

STOP = False


def _handle_signal(_signum, _frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _ensure_display(display: str) -> None:
    disp_num = display.lstrip(":")
    sock = Path(f"/tmp/.X11-unix/X{{disp_num}}")
    if not sock.exists():
        subprocess.run(
            ["sudo", "sh", "-c", f"nohup Xorg {{display}} -noreset >/tmp/xorg-{{disp_num}}.log 2>&1 </dev/null &"],
            check=False,
        )
        for _ in range(20):
            if sock.exists():
                break
            time.sleep(0.5)
    subprocess.run(["sudo", "chmod", "a+rw", str(sock)], check=False)
    env = os.environ.copy()
    env["DISPLAY"] = display
    subprocess.run(["xhost", "+local:"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    # Start an isolated fluxbox WM per display if not already running on it
    wm_check = subprocess.run(["xprop", "-root", "_NET_SUPPORTING_WM_CHECK"], env=env, capture_output=True, text=True, check=False)
    if wm_check.returncode != 0 or "no such atom" in wm_check.stdout.lower():
        subprocess.Popen(["fluxbox"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(0.5)


def _start_slot(slot: dict) -> subprocess.Popen:
    _ensure_display(slot["display"])
    wine_prefix = str(Path(slot["wine_prefix"]).expanduser())
    state_dir = str(Path(slot["state_dir"]).expanduser())
    log_path = Path(slot["log_path"]).expanduser()
    Path(wine_prefix).mkdir(parents=True, exist_ok=True)
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = CONFIG["command_template"].format(
        slot=slot["index"],
        display=slot["display"],
        port=slot["bridge_port"],
        wine_prefix=wine_prefix,
        state_dir=state_dir,
    )
    env = os.environ.copy()
    env.update(
        {{
            "DISPLAY": slot["display"],
            "WINEPREFIX": wine_prefix,
            "XDG_CONFIG_HOME": str(Path(state_dir) / "config"),
            "XDG_DATA_HOME": str(Path(state_dir) / "data"),
            "VIDYAGYM_SLOT_INDEX": str(slot["index"]),
            "VIDYAGYM_BRIDGE_PORT": str(slot["bridge_port"]),
        }}
    )
    log_fh = log_path.open("ab")
    cwd = str(Path(CONFIG["workdir"]).expanduser()) if CONFIG.get("workdir") else None
    return subprocess.Popen(
        ["bash", "-lc", f'[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"; {{cmd}}'],
        env=env,
        cwd=cwd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )


def _write_status(procs: dict[int, subprocess.Popen], restarts: dict[int, int], last_rc: dict[int, int | None], running: bool) -> None:
    payload = {{
        "pool_name": CONFIG["pool_name"],
        "supervisor_pid": os.getpid(),
        "running": running,
        "slots": [
            {{
                "index": s["index"],
                "display": s["display"],
                "bridge_port": s["bridge_port"],
                "pid": procs[s["index"]].pid if s["index"] in procs else None,
                "alive": s["index"] in procs and procs[s["index"]].poll() is None,
                "port_open": _port_open(s["bridge_port"]),
                "restarts": restarts.get(s["index"], 0),
                "last_exit_code": last_rc.get(s["index"]),
            }}
            for s in SLOTS
        ],
    }}
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    FLEET_DIR.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    procs: dict[int, subprocess.Popen] = {{}}
    restarts: dict[int, int] = {{s["index"]: 0 for s in SLOTS}}
    last_rc: dict[int, int | None] = {{s["index"]: None for s in SLOTS}}

    try:
        for slot in SLOTS:
            procs[slot["index"]] = _start_slot(slot)
        _write_status(procs, restarts, last_rc, running=True)

        while not STOP:
            time.sleep(float(CONFIG["health_check_interval_s"]))
            for slot in SLOTS:
                idx = slot["index"]
                proc = procs[idx]
                rc = proc.poll()
                if rc is not None:
                    last_rc[idx] = rc
                    if restarts[idx] < int(CONFIG["max_restarts"]):
                        restarts[idx] += 1
                        procs[idx] = _start_slot(slot)
            _write_status(procs, restarts, last_rc, running=True)
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
        _write_status(procs, restarts, last_rc, running=False)
        try:
            PID_PATH.unlink(missing_ok=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def start_gpu_pool(
    provider: ClusterProvider,
    cluster: str,
    spec: GpuPoolSpec,
) -> GpuPoolStatus:
    """Deploy and start an isolated multi-instance GPU pool on an existing VM."""

    script_text = render_pool_supervisor_script(spec)
    remote_script = f"~/.vidyagym-infra/fleet/{spec.pool_name}.py"

    with tempfile.TemporaryDirectory(prefix="vg-pool-") as tmp:
        local_script = Path(tmp) / f"{spec.pool_name}.py"
        local_script.write_text(script_text, encoding="utf-8")
        provider.exec(cluster, "mkdir -p ~/.vidyagym-infra/fleet")
        provider.rsync(cluster, str(local_script), remote_script, direction="up")

    launch_cmd = (
        f"chmod +x {remote_script} && "
        f"setsid -f ~/vidyagym-venv/bin/python {remote_script} "
        f">~/.vidyagym-infra/fleet/{spec.pool_name}.supervisor.log 2>&1 </dev/null && "
        f"sleep 1.5"
    )
    res = provider.exec(cluster, launch_cmd)
    if not res.ok:
        raise FleetError(f"Failed to start GPU pool {spec.pool_name!r} on {cluster!r}: {res.stderr}")
    return gpu_pool_status(provider, cluster, spec.pool_name)


def gpu_pool_status(
    provider: ClusterProvider,
    cluster: str,
    pool_name: str = "default",
) -> GpuPoolStatus:
    """Query live status JSON of a GPU pool running on `cluster`."""

    res = provider.exec(
        cluster,
        f"cat ~/.vidyagym-infra/fleet/{shlex.quote(pool_name)}.status.json 2>/dev/null || true",
    )
    if not res.stdout.strip():
        return GpuPoolStatus(pool_name=pool_name, running=False, slots=[])
    try:
        return GpuPoolStatus.model_validate_json(res.stdout)
    except Exception as exc:
        raise FleetError(f"Invalid pool status JSON for {pool_name!r}: {exc}") from exc


def stop_gpu_pool(
    provider: ClusterProvider,
    cluster: str,
    pool_name: str = "default",
) -> None:
    """Stop a running GPU pool supervisor and all its slot processes."""

    pid_file = f"~/.vidyagym-infra/fleet/{shlex.quote(pool_name)}.pid"
    res = provider.exec(
        cluster,
        f'if [ -f {pid_file} ]; then kill "$(cat {pid_file})" 2>/dev/null || true; fi',
    )
    if not res.ok:
        raise FleetError(f"Failed to stop GPU pool {pool_name!r} on {cluster!r}: {res.stderr}")


# ---------------------------------------------------------------------------
# Multi-VM Fan-Out via SkyPilot Managed Jobs (Spot + Preemption Recovery)
# ---------------------------------------------------------------------------


class ManagedFleetSpec(BaseModel):
    """Fan-out rollout/eval job submitted across `num_workers` managed spot VMs."""

    name: str
    command: str
    num_workers: int = Field(default=2, ge=1, le=256)
    workspace: Path | None = None
    gcs_output_uri: str | None = None
    recovery_strategy: str = "ACTIVE_MIGRATION"
    max_restarts_on_errors: int = Field(default=2, ge=0)
    env: dict[str, str] = Field(default_factory=dict)


class ManagedJobInfo(BaseModel):
    """Summary of one SkyPilot managed job."""

    job_id: int | None = None
    name: str = ""
    status: str = "UNKNOWN"
    resources: str | None = None
    recoveries: int = 0


def _import_sky_jobs() -> tuple[Any, Any]:
    try:
        import sky
        from sky import jobs
    except ImportError as exc:
        raise ProviderError(
            "SkyPilot is not installed. Install with: `uv sync --extra gcp`"
        ) from exc
    return sky, jobs


def build_worker_run_script(fleet_spec: ManagedFleetSpec, worker_id: int) -> str:
    """Build the per-worker bash script executed inside each managed spot VM."""

    lines = [
        "set -euo pipefail",
        '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
        f"bash {REMOTE_BOOTSTRAP_DIR}/display.sh",
        f"export VIDYAGYM_WORKER_ID={worker_id}",
        f"export VIDYAGYM_NUM_WORKERS={fleet_spec.num_workers}",
        fleet_spec.command,
    ]
    if fleet_spec.gcs_output_uri:
        uri = fleet_spec.gcs_output_uri.rstrip("/") + f"/worker-{worker_id}/"
        lines.append(
            f'if [ -d evidence ]; then gcloud storage rsync -r evidence {shlex.quote(uri)}; fi'
        )
    return "\n".join(lines)


def launch_managed_fleet(
    cluster_spec: ClusterSpec,
    fleet_spec: ManagedFleetSpec,
    *,
    use_baked_image: bool = False,
) -> list[int]:
    """Launch `num_workers` SkyPilot managed spot jobs with automatic preemption recovery."""

    sky, sky_jobs = _import_sky_jobs()

    res_kwargs = resources_dict(cluster_spec)
    res_kwargs["use_spot"] = True
    res_kwargs["job_recovery"] = {
        "strategy": fleet_spec.recovery_strategy,
        "max_restarts_on_errors": fleet_spec.max_restarts_on_errors,
    }

    submitted_ids: list[int] = []
    with stage_bootstrap(cluster_spec) as staged:
        for worker_id in range(fleet_spec.num_workers):
            worker_envs = {
                **staged.envs,
                **fleet_spec.env,
                "VIDYAGYM_WORKER_ID": str(worker_id),
                "VIDYAGYM_NUM_WORKERS": str(fleet_spec.num_workers),
            }
            worker_name = (
                f"{fleet_spec.name}-w{worker_id}"
                if fleet_spec.num_workers > 1
                else fleet_spec.name
            )
            task = sky.Task(
                name=worker_name,
                setup=None if use_baked_image else staged.setup,
                run=build_worker_run_script(fleet_spec, worker_id),
                workdir=str(fleet_spec.workspace.expanduser().resolve())
                if fleet_spec.workspace
                else None,
                envs=worker_envs,
                file_mounts=staged.file_mounts,
                resources=sky.Resources(**res_kwargs),
            )
            req_id = sky_jobs.launch(task, name=worker_name)
            job_ids, _handle = sky.stream_and_get(req_id)
            if isinstance(job_ids, list):
                submitted_ids.extend(int(j) for j in job_ids if j is not None)
            elif isinstance(job_ids, int):
                submitted_ids.append(job_ids)
    return submitted_ids


def managed_fleet_queue(*, refresh: bool = True, skip_finished: bool = False) -> list[ManagedJobInfo]:
    """Return all SkyPilot managed jobs."""

    sky, sky_jobs = _import_sky_jobs()
    req_id = sky_jobs.queue(refresh=refresh, skip_finished=skip_finished)
    raw = sky.get(req_id) or []
    records = raw[0] if isinstance(raw, tuple) else raw
    out: list[ManagedJobInfo] = []
    for rec in records:
        get = rec.get if isinstance(rec, dict) else lambda k, d=None: getattr(rec, k, d)
        st = get("status", "UNKNOWN")
        st_str = st.name if hasattr(st, "name") else str(st)
        out.append(
            ManagedJobInfo(
                job_id=get("job_id"),
                name=str(get("job_name") or get("name") or ""),
                status=st_str,
                resources=get("resources"),
                recoveries=int(get("recovery_count") or 0),
            )
        )
    return out


def cancel_managed_fleet(
    *,
    name: str | None = None,
    job_ids: list[int] | None = None,
    cancel_all: bool = False,
) -> None:
    """Cancel one or more SkyPilot managed jobs."""

    sky, sky_jobs = _import_sky_jobs()
    req_id = sky_jobs.cancel(name=name, job_ids=job_ids, all=cancel_all)
    sky.stream_and_get(req_id)
