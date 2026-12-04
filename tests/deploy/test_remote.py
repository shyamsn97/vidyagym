"""Tests for Mode A (`serve`) and Mode B (`run`) in `vidyagym.deploy.remote`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from vidyagym.deploy import remote
from vidyagym.deploy.providers.base import ExecResult, JobResult


class FakeProvider:
    def __init__(self) -> None:
        self.exec_calls: list[str] = []
        self.rsync_calls: list[tuple[str, str, str]] = []
        self.job_calls: list[str] = []

    def ssh_target(self, name: str) -> str:
        return name

    def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
        self.exec_calls.append(command)
        if "pgrep -nf" in command:
            return ExecResult(returncode=0, stdout="4242\n", stderr="")
        if "find . -maxdepth 4 -type d -name evidence" in command:
            return ExecResult(returncode=0, stdout="./vidyagym-sts2/evidence\n", stderr="")
        return ExecResult(returncode=0, stdout="", stderr="")

    def rsync(
        self,
        name: str,
        src: str,
        dst: str,
        *,
        direction: Literal["up", "down"],
        excludes: Sequence[str] = (),
    ) -> None:
        self.rsync_calls.append((direction, src, dst))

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
        self.job_calls.append(script)
        return JobResult(job_id=9, status="SUCCEEDED", output="", exit_code=0)


def test_mode_a_serve_loopback_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = tmp_path / "sts2"
    (ws / "vidyagym-sts2").mkdir(parents=True)
    (ws / "vidyagym-sts2" / "vidyagym.yaml").write_text("id: sts2\nport: 7791\n", encoding="utf-8")

    provider = FakeProvider()
    tunnel_events: list[str] = []

    class FakeTunnel:
        def __init__(self, target: str, forwards: list[Any]) -> None:
            self.target = target
            self.forwards = forwards
            self._alive = False

        def start(self, **kwargs: Any) -> FakeTunnel:
            self._alive = True
            tunnel_events.append("start")
            return self

        def is_alive(self) -> bool:
            return self._alive

        def stop(self) -> None:
            self._alive = False
            tunnel_events.append("stop")

    monkeypatch.setattr(remote, "SSHTunnel", FakeTunnel)
    monkeypatch.setattr(remote, "pick_free_local_port", lambda p=None: p or 18765)
    monkeypatch.setattr(
        remote,
        "_probe_host_server",
        lambda url, token: {"workspace": "/home/u/ws", "packages": {"sts2": "vidyagym-sts2"}},
    )

    with remote.start_remote_host_session(provider, "dev", ws) as sess:
        assert sess.host_url == "http://127.0.0.1:8765"
        assert sess.bridge_host == "127.0.0.1"
        assert len(sess.host_token) >= 20
        assert [f.remote_port for f in sess.forwards] == [8765, 7791]
        assert "VIDYAGYM_HOST_URL=http://127.0.0.1:8765" in sess.export_shell_snippet()
        # Security guardrail: HostServer must always bind loopback 127.0.0.1
        serve_cmd = next(c for c in provider.exec_calls if "vidyagym host serve" in c)
        assert "--bind 127.0.0.1" in serve_cmd
        assert "0.0.0.0" not in serve_cmd

    assert tunnel_events == ["start", "stop"]
    assert any("kill 4242" in c for c in provider.exec_calls)


def test_mode_b_run_remote_job_syncs_workspace_and_evidence(tmp_path: Path) -> None:
    ws = tmp_path / "sts2"
    ws.mkdir()
    provider = FakeProvider()

    result, pulled = remote.run_remote_job(
        provider,
        "dev",
        ["vidyagym", "qualify", "sts2/boss_fight"],
        workspace=ws,
        sync_evidence=True,
    )

    assert result.ok
    assert any(d == "up" for d, _, _ in provider.rsync_calls)
    assert any(d == "down" and "evidence" in src for d, src, _ in provider.rsync_calls)
    assert len(pulled) == 1
    assert pulled[0].name == "evidence"
    assert "vidyagym qualify sts2/boss_fight" in provider.job_calls[0]


def test_mode_a_serve_modal_encrypted_tunnel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    class FakeModalProvider(FakeProvider):
        def tunnels(self, name: str) -> dict[int, Any]:
            return {8765: SimpleNamespace(url="https://abc123.modal.run")}

        def status(self, name: str | None = None, *, refresh: bool = True) -> list[Any]:
            return [SimpleNamespace(name=name or "m1", status="UP")]

    ws = tmp_path / "sts2"
    ws.mkdir()
    provider = FakeModalProvider()

    monkeypatch.setattr(
        remote,
        "_probe_host_server",
        lambda url, token: {"workspace": "/root/ws", "packages": {"sts2": "vidyagym-sts2"}},
    )

    with remote.start_remote_host_session(provider, "m1", ws) as sess:
        assert sess.host_url == "https://abc123.modal.run"
        assert sess.tunnel.is_alive() is True
        serve_cmd = next(c for c in provider.exec_calls if "vidyagym host serve" in c)
        assert "--bind 0.0.0.0" in serve_cmd

    assert any("kill 4242" in c for c in provider.exec_calls)


def test_modal_helpers_shell_path_and_gpu() -> None:
    from vidyagym.deploy.providers.modal_provider import (
        _normalize_modal_gpu,
        _remote_shell_path,
    )

    assert _normalize_modal_gpu("L4:1") == "L4"
    assert _normalize_modal_gpu("L4:2") == "L4:2"
    assert _normalize_modal_gpu(None) is None

    assert _remote_shell_path("~") == '"$HOME"'
    assert _remote_shell_path("~/vidyagym-workspaces/sts2/") == '"$HOME"/vidyagym-workspaces/sts2'
    assert _remote_shell_path("/tmp/foo bar/") == "'/tmp/foo bar'"

