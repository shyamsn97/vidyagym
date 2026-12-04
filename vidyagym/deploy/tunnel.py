"""SSH port-forwarding tunnels for VidyaGym `HostServer` and game bridge ports."""

from __future__ import annotations

import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class TunnelError(RuntimeError):
    """Raised when an SSH port-forwarding tunnel fails to start or dies unexpectedly."""


@dataclass(frozen=True)
class PortForward:
    """One local-to-remote loopback TCP forward (`-L local_port:remote_host:remote_port`)."""

    local_port: int
    remote_port: int
    remote_host: str = "127.0.0.1"
    label: str = ""

    def ssh_spec(self) -> str:
        return f"127.0.0.1:{self.local_port}:{self.remote_host}:{self.remote_port}"


def is_local_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    """Return True if a TCP service is accepting connections on `host:port`."""

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pick_free_local_port(preferred: int | None = None, host: str = "127.0.0.1") -> int:
    """Return `preferred` if bindable on localhost, else allocate an ephemeral port."""

    if preferred is not None and preferred > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def discover_workspace_ports(workspace: Path) -> list[int]:
    """Scan `vidyagym.yaml` manifests inside `workspace` and return unique declared bridge ports."""

    root = workspace.expanduser().resolve()
    if not root.is_dir():
        return []

    ports: list[int] = []
    seen: set[int] = set()
    candidates = sorted(root.rglob("vidyagym.yaml"))
    for manifest_path in candidates:
        if any(part in {".git", ".venv", "venv", "node_modules", "__pycache__"} for part in manifest_path.parts):
            continue
        try:
            raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(raw, dict):
            port_val = raw.get("port")
            if isinstance(port_val, int) and 1 <= port_val <= 65535 and port_val not in seen:
                seen.add(port_val)
                ports.append(port_val)
    return ports


class SSHTunnel:
    """Managed background `ssh -N -L ...` port forwarder."""

    def __init__(
        self,
        ssh_target: str,
        forwards: Sequence[PortForward],
        *,
        extra_ssh_args: Sequence[str] = (),
    ) -> None:
        if not forwards:
            raise ValueError("SSHTunnel requires at least one PortForward")
        self.ssh_target = ssh_target
        self.forwards = list(forwards)
        self.extra_ssh_args = list(extra_ssh_args)
        self._proc: subprocess.Popen[str] | None = None

    def build_command(self) -> list[str]:
        cmd = [
            "ssh",
            "-N",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        for fwd in self.forwards:
            cmd.extend(["-L", fwd.ssh_spec()])
        cmd.extend(self.extra_ssh_args)
        cmd.append(self.ssh_target)
        return cmd

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, *, wait_ports: Sequence[int] = (), timeout: float = 20.0) -> SSHTunnel:
        if self.is_alive():
            return self
        cmd = self.build_command()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        ports_to_check = list(wait_ports) if wait_ports else [self.forwards[0].local_port]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = self._proc.stderr.read().strip() if self._proc.stderr else ""
                raise TunnelError(
                    f"SSH tunnel to {self.ssh_target!r} exited ({self._proc.returncode}): {stderr}"
                )
            if all(is_local_port_open(p) for p in ports_to_check):
                return self
            time.sleep(0.2)

        self.stop()
        raise TunnelError(
            f"Timed out after {timeout:.0f}s waiting for SSH tunnel ports {ports_to_check} on {self.ssh_target!r}"
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def __enter__(self) -> SSHTunnel:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()
