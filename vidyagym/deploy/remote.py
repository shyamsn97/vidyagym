"""Remote VidyaGym execution: Mode A (`serve` over SSH tunnel) and Mode B (`run` tracked job)."""

from __future__ import annotations

import json
import os
import secrets
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym.deploy.providers.base import ClusterProvider, JobResult, ProviderError
from vidyagym.deploy.tunnel import (
    PortForward,
    SSHTunnel,
    discover_workspace_ports,
    pick_free_local_port,
)

WORKSPACE_RSYNC_EXCLUDES: tuple[str, ...] = (
    ".git/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".ruff_cache/",
    ".DS_Store",
    "*.frames.npz",
    "evidence/runs/",
    "evidence/traces/",
)

REMOTE_WORKSPACES_ROOT = "~/vidyagym-workspaces"


class RemoteExecutionError(RuntimeError):
    """Raised when starting or communicating with a remote VidyaGym host fails."""


def remote_workspace_path(workspace: Path) -> str:
    """Deterministic remote workspace path for a local directory."""

    safe_name = workspace.expanduser().resolve().name or "workspace"
    return f"{REMOTE_WORKSPACES_ROOT}/{safe_name}"


def sync_workspace_up(
    provider: ClusterProvider,
    cluster: str,
    workspace: Path,
    *,
    remote_dir: str | None = None,
) -> str:
    """Rsync a local VidyaGym workspace up to the VM and return its remote path."""

    local_dir = workspace.expanduser().resolve()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {local_dir}")
    dst = remote_dir or remote_workspace_path(local_dir)
    mkdir_res = provider.exec(cluster, f"mkdir -p {dst}")
    if not mkdir_res.ok:
        raise ProviderError(f"Failed to create remote workspace {dst}: {mkdir_res.stderr}")
    provider.rsync(
        cluster,
        str(local_dir) + "/",
        dst + "/",
        direction="up",
        excludes=WORKSPACE_RSYNC_EXCLUDES,
    )
    return dst


def sync_evidence_down(
    provider: ClusterProvider,
    cluster: str,
    remote_dir: str,
    local_workspace: Path,
) -> list[Path]:
    """Pull back any `evidence/` directories created inside `remote_dir` on the VM."""

    local_root = local_workspace.expanduser().resolve()
    probe = provider.exec(
        cluster,
        f"cd {remote_dir} && find . -maxdepth 4 -type d -name evidence | sort",
    )
    if not probe.ok or not probe.stdout.strip():
        return []

    synced: list[Path] = []
    for rel in probe.stdout.splitlines():
        rel_clean = rel.strip().removeprefix("./")
        if not rel_clean:
            continue
        local_dst = local_root / rel_clean
        local_dst.mkdir(parents=True, exist_ok=True)
        provider.rsync(
            cluster,
            f"{remote_dir}/{rel_clean}/",
            str(local_dst) + "/",
            direction="down",
        )
        synced.append(local_dst)
    return synced


def _probe_host_server(url: str, token: str, timeout: float = 5.0) -> dict[str, Any] | None:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/packages",
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return None


class _ModalTunnelHandle:
    """Lifecycle adapter matching `SSHTunnel` for Modal encrypted HTTPS tunnels."""

    def __init__(self, provider: Any, cluster: str) -> None:
        self._provider = provider
        self._cluster = cluster
        self._active = True

    def is_alive(self) -> bool:
        if not self._active:
            return False
        try:
            statuses = self._provider.status(self._cluster, refresh=True)
            return bool(statuses and statuses[0].status == "UP")
        except Exception:
            return False

    def stop(self) -> None:
        self._active = False


@dataclass
class ServeSession:
    """Live Mode A session: remote `HostServer` + SSH or Modal encrypted tunnel."""

    cluster: str
    provider: ClusterProvider
    remote_workspace: str
    remote_pid: int
    host_url: str
    host_token: str
    bridge_host: str
    forwards: list[PortForward]
    tunnel: SSHTunnel | _ModalTunnelHandle
    packages: dict[str, Any]

    def env(self) -> dict[str, str]:
        """Environment variables required by local `vidyagym` to talk to this remote host."""

        return {
            "VIDYAGYM_HOST_URL": self.host_url,
            "VIDYAGYM_HOST_TOKEN": self.host_token,
            "VIDYAGYM_BRIDGE_HOST": self.bridge_host,
        }

    def export_shell_snippet(self) -> str:
        """Copy-pasteable `export ...` commands for an interactive shell."""

        return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in self.env().items())

    def stop(self) -> None:
        """Close the SSH tunnel and terminate the remote `vidyagym host serve` process."""

        self.tunnel.stop()
        if self.remote_pid > 0:
            self.provider.exec(
                self.cluster,
                f"kill {self.remote_pid} 2>/dev/null || true",
            )

    def __enter__(self) -> ServeSession:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def start_remote_host_session(
    provider: ClusterProvider,
    cluster: str,
    workspace: Path,
    *,
    remote_host_port: int = 8765,
    local_host_port: int | None = None,
    extra_bridge_ports: Sequence[int] = (),
    sync: bool = True,
    token: str | None = None,
    ready_timeout: float = 30.0,
) -> ServeSession:
    """Mode A: Start loopback-only `vidyagym host serve` on `cluster` and tunnel it to localhost."""

    local_ws = workspace.expanduser().resolve()
    remote_ws = (
        sync_workspace_up(provider, cluster, local_ws)
        if sync
        else remote_workspace_path(local_ws)
    )

    host_token = token or secrets.token_urlsafe(24)
    is_modal = hasattr(provider, "tunnels")

    # On SSH-backed cloud VMs, ALWAYS bind loopback 127.0.0.1 (never 0.0.0.0).
    # On Modal Sandboxes (no public IP; only explicit Modal TLS encrypted_ports),
    # bind 0.0.0.0 inside the isolated gVisor netns so Modal's encrypted tunnel can reach it,
    # still gated by the random bearer token.
    bind_addr = "0.0.0.0" if is_modal else "127.0.0.1"

    start_script = "\n".join(
        [
            "set -euo pipefail",
            '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
            'if [ -f "$HOME/.vidyagym-infra/bootstrap/display.sh" ]; then bash "$HOME/.vidyagym-infra/bootstrap/display.sh" >/tmp/vg-display.log 2>&1; fi',
            'mkdir -p "$HOME/.vidyagym-infra/logs"',
            f"mkdir -p {remote_ws}",
            (
                "nohup vidyagym host serve "
                f"--workspace {remote_ws} "
                f"--bind {bind_addr} "
                f"--port {remote_host_port} "
                f"--token {shlex.quote(host_token)} "
                "--approve auto "
                '>"$HOME/.vidyagym-infra/logs/host-serve.log" 2>&1 </dev/null &'
            ),
            "sleep 0.5",
            f"pgrep -nf 'vidyagym host serve.*--port {remote_host_port}'",
        ]
    )
    res = provider.exec(cluster, start_script)
    if not res.ok:
        log_tail = provider.exec(
            cluster,
            'tail -n 30 "$HOME/.vidyagym-infra/logs/host-serve.log" 2>/dev/null || true',
        ).stdout
        raise RemoteExecutionError(
            f"Failed to start remote vidyagym host serve on {cluster!r}: {res.stderr}\n{log_tail}"
        )

    pid_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().isdigit()]
    remote_pid = int(pid_lines[-1]) if pid_lines else -1

    if is_modal:
        modal_tunnels = provider.tunnels(cluster)  # type: ignore[attr-defined]
        host_tunnel = modal_tunnels.get(remote_host_port)
        if host_tunnel is None:
            if remote_pid > 0:
                provider.exec(cluster, f"kill {remote_pid} 2>/dev/null || true")
            raise RemoteExecutionError(
                f"Modal sandbox {cluster!r} has no encrypted tunnel for port {remote_host_port}. "
                f"Launch with `vg-infra up --config configs/modal-l4-dev.yaml --port {remote_host_port}`."
            )
        host_url = str(host_tunnel.url).rstrip("/")
        tunnel_handle: SSHTunnel | _ModalTunnelHandle = _ModalTunnelHandle(provider, cluster)
        forwards = [
            PortForward(
                local_port=remote_host_port,
                remote_port=remote_host_port,
                label=f"modal-tls ({host_url})",
            )
        ]
        try:
            deadline = time.monotonic() + ready_timeout
            packages: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                packages = _probe_host_server(host_url, host_token)
                if packages is not None:
                    break
                time.sleep(0.4)
            if packages is None:
                log_tail = provider.exec(
                    cluster,
                    'tail -n 30 "$HOME/.vidyagym-infra/logs/host-serve.log" 2>/dev/null || true; ps -ef | grep -i vidyagym || true',
                ).stdout
                raise RemoteExecutionError(
                    f"Modal HostServer did not answer GET /packages at {host_url} within {ready_timeout:.0f}s\n{log_tail}"
                )
        except Exception:
            if remote_pid > 0:
                provider.exec(cluster, f"kill {remote_pid} 2>/dev/null || true")
            raise

        return ServeSession(
            cluster=cluster,
            provider=provider,
            remote_workspace=remote_ws,
            remote_pid=remote_pid,
            host_url=host_url,
            host_token=host_token,
            bridge_host="127.0.0.1",
            forwards=forwards,
            tunnel=tunnel_handle,
            packages=packages,
        )

    # SSH-backed cluster path (GCP L4 / SkyPilot)
    chosen_host_port = pick_free_local_port(local_host_port or remote_host_port)
    forwards = [
        PortForward(
            local_port=chosen_host_port,
            remote_port=remote_host_port,
            label="host-server",
        )
    ]

    discovered_ports = discover_workspace_ports(local_ws)
    all_bridge_ports: list[int] = []
    for p in [*discovered_ports, *extra_bridge_ports]:
        if p != remote_host_port and p not in all_bridge_ports:
            all_bridge_ports.append(p)

    for bp in all_bridge_ports:
        forwards.append(
            PortForward(
                local_port=pick_free_local_port(bp),
                remote_port=bp,
                label="bridge",
            )
        )

    tunnel = SSHTunnel(provider.ssh_target(cluster), forwards)
    try:
        tunnel.start(wait_ports=[chosen_host_port], timeout=ready_timeout)
        host_url = f"http://127.0.0.1:{chosen_host_port}"
        deadline = time.monotonic() + ready_timeout
        packages = None
        while time.monotonic() < deadline:
            packages = _probe_host_server(host_url, host_token)
            if packages is not None:
                break
            if not tunnel.is_alive():
                raise RemoteExecutionError("SSH tunnel died before HostServer became ready")
            time.sleep(0.3)
        if packages is None:
            raise RemoteExecutionError(
                f"Remote HostServer did not answer GET /packages at {host_url} within {ready_timeout:.0f}s"
            )
    except Exception:
        tunnel.stop()
        if remote_pid > 0:
            provider.exec(cluster, f"kill {remote_pid} 2>/dev/null || true")
        raise

    return ServeSession(
        cluster=cluster,
        provider=provider,
        remote_workspace=remote_ws,
        remote_pid=remote_pid,
        host_url=host_url,
        host_token=host_token,
        bridge_host="127.0.0.1",
        forwards=forwards,
        tunnel=tunnel,
        packages=packages,
    )


def run_local_with_remote_host(
    session: ServeSession,
    command: Sequence[str],
) -> int:
    """Execute a local command with `VIDYAGYM_HOST_*` env vars pointing at `session`."""

    env = os.environ.copy()
    env.update(session.env())
    res = subprocess.run(list(command), env=env, check=False)
    return res.returncode


def run_remote_job(
    provider: ClusterProvider,
    cluster: str,
    command: Sequence[str],
    *,
    workspace: Path | None = None,
    sync_evidence: bool = True,
    env: dict[str, str] | None = None,
) -> tuple[JobResult, list[Path]]:
    """Mode B: Sync workspace, run command as a tracked SkyPilot job, and pull evidence back."""

    remote_ws: str | None = None
    if workspace is not None:
        remote_ws = sync_workspace_up(provider, cluster, workspace)

    cmd_str = " ".join(shlex.quote(arg) for arg in command)
    script_lines = [
        "set -euo pipefail",
        '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"',
        'if [ -f "$HOME/.vidyagym-infra/bootstrap/display.sh" ]; then bash "$HOME/.vidyagym-infra/bootstrap/display.sh"; fi',
    ]
    if remote_ws is not None:
        script_lines.append(f"cd {remote_ws}")
    script_lines.append(cmd_str)

    result = provider.launch_job(
        cluster,
        "\n".join(script_lines),
        env=env,
        capture_output=False,
    )

    pulled: list[Path] = []
    if sync_evidence and workspace is not None and remote_ws is not None:
        pulled = sync_evidence_down(provider, cluster, remote_ws, workspace)

    return result, pulled
