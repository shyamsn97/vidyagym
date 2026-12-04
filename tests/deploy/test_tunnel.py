"""Tests for `vidyagym.deploy.tunnel`."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vidyagym.deploy.tunnel import (
    PortForward,
    SSHTunnel,
    TunnelError,
    discover_workspace_ports,
    pick_free_local_port,
)


def test_port_forward_ssh_spec() -> None:
    fwd = PortForward(local_port=8765, remote_port=8765, label="host-server")
    assert fwd.ssh_spec() == "127.0.0.1:8765:127.0.0.1:8765"


def test_pick_free_local_port_avoids_bound_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        chosen = pick_free_local_port(preferred=busy_port)
        assert chosen != busy_port
        assert chosen > 0


def test_discover_workspace_ports_skips_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "pkg_a").mkdir()
    (tmp_path / "pkg_a" / "vidyagym.yaml").write_text("id: a\nport: 7791\n", encoding="utf-8")
    (tmp_path / "pkg_b").mkdir()
    (tmp_path / "pkg_b" / "vidyagym.yaml").write_text("id: b\nport: 7795\n", encoding="utf-8")
    (tmp_path / ".venv" / "pkg_c").mkdir(parents=True)
    (tmp_path / ".venv" / "pkg_c" / "vidyagym.yaml").write_text("id: c\nport: 9999\n", encoding="utf-8")

    assert discover_workspace_ports(tmp_path) == [7791, 7795]


def test_ssh_tunnel_command_and_early_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    tunnel = SSHTunnel(
        "dev",
        [
            PortForward(local_port=8765, remote_port=8765),
            PortForward(local_port=7791, remote_port=7791),
        ],
    )
    cmd = tunnel.build_command()
    assert cmd[:3] == ["ssh", "-N", "-T"]
    assert "ExitOnForwardFailure=yes" in cmd
    assert "127.0.0.1:8765:127.0.0.1:8765" in cmd
    assert "127.0.0.1:7791:127.0.0.1:7791" in cmd
    assert cmd[-1] == "dev"

    class DeadProc:
        returncode = 255

        def __init__(self) -> None:
            import io

            self.stderr = io.StringIO("Permission denied (publickey)")

        def poll(self) -> int:
            return 255

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: DeadProc())
    with pytest.raises(TunnelError, match="Permission denied"):
        tunnel.start(timeout=2.0)


def test_ssh_tunnel_requires_forwards() -> None:
    with pytest.raises(ValueError, match="at least one PortForward"):
        SSHTunnel("dev", [])


def test_ssh_tunnel_lifecycle_with_mock_proc(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped = False

    class LiveProc:
        def __init__(self) -> None:
            self._alive = True

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            nonlocal stopped
            stopped = True
            self._alive = False

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: LiveProc())
    monkeypatch.setattr("vidyagym.deploy.tunnel.is_local_port_open", lambda p, **kw: True)

    t = SSHTunnel("dev", [PortForward(8765, 8765)])
    with t:
        assert t.is_alive()
    assert stopped
    assert not t.is_alive()


def _unused(_: Any) -> None:
    return None
