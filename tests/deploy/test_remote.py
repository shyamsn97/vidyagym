"""Tests for Mode B (`run_remote_job`) and Modal helpers in `vidyagym.deploy.remote`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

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
    assert "VIDYAGYM_OPTIMIZE_UNTIL_EPOCH" not in provider.job_calls[0]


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


def test_run_remote_job_syncs_full_workspace_even_on_failure(tmp_path: Path) -> None:
    ws = tmp_path / "new_ror2_ws"  # does not exist yet
    provider = FakeProvider()

    def _failing_job(*args, **kwargs):
        provider.job_calls.append(args[1])
        return JobResult(job_id=10, status="FAILED", output="quota exceeded", exit_code=1)

    provider.launch_job = _failing_job  # type: ignore[method-assign]

    result, pulled = remote.run_remote_job(
        provider,
        "dev",
        ["codex", "exec", "..."],
        workspace=ws,
        sync_workspace=True,
    )

    assert not result.ok
    assert ws.is_dir()
    assert any(d == "up" for d, _, _ in provider.rsync_calls)
    assert any(d == "down" and "new_ror2_ws" in src for d, src, _ in provider.rsync_calls)
    assert pulled == [ws.resolve()]


def test_download_from_modal_volume_skips_intenum_directories(tmp_path: Path) -> None:
    from enum import IntEnum
    from types import SimpleNamespace

    from vidyagym.deploy.providers.modal_provider import _download_from_modal_volume

    class FakeFileEntryType(IntEnum):
        FILE = 1
        DIRECTORY = 2
        SYMLINK = 3

    entries = [
        SimpleNamespace(path="ws/.claude", type=FakeFileEntryType.DIRECTORY),
        SimpleNamespace(path="ws/.claude/skills", type=FakeFileEntryType.DIRECTORY),
        SimpleNamespace(path="ws/.claude/skills/SKILL.md", type=FakeFileEntryType.FILE),
        SimpleNamespace(path="ws/vidyagym-cs2/NOTES.md", type=FakeFileEntryType.FILE),
        SimpleNamespace(path="ws/notes/big.frames.npz", type=FakeFileEntryType.FILE),
        SimpleNamespace(path="ws/link", type=FakeFileEntryType.SYMLINK),
    ]
    payloads = {
        "ws/.claude/skills/SKILL.md": b"skill",
        "ws/vidyagym-cs2/NOTES.md": b"notes",
        "ws/notes/big.frames.npz": b"huge",
    }

    class FakeVol:
        def listdir(self, prefix: str, recursive: bool = False):
            return entries

        def read_file_into_fileobj(self, path: str, f) -> None:
            assert path in payloads, f"tried to read non-file: {path}"
            f.write(payloads[path])

    fake_modal = SimpleNamespace(Volume=SimpleNamespace(from_name=lambda name: FakeVol()))
    _download_from_modal_volume(fake_modal, "vol", "ws", tmp_path, {"*.frames.npz"})

    assert (tmp_path / ".claude/skills/SKILL.md").read_bytes() == b"skill"
    assert (tmp_path / "vidyagym-cs2/NOTES.md").read_bytes() == b"notes"
    assert not (tmp_path / "notes/big.frames.npz").exists()
    assert not (tmp_path / "link").exists()


def test_run_remote_job_injects_soft_deadline_and_timeout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(remote.time, "time", lambda: 10000)
    ws = tmp_path / "cs2"
    ws.mkdir()
    provider = FakeProvider()
    provider.remaining_seconds = lambda name: 5400  # type: ignore[attr-defined]

    remote.run_remote_job(provider, "dev", ["echo", "hi"], workspace=ws, sync_workspace=True)
    script = provider.job_calls[0]
    assert "VIDYAGYM_DEADLINE_EPOCH=15220" in script
    assert "VIDYAGYM_OPTIMIZE_UNTIL_EPOCH=14020" in script
    assert "VIDYAGYM_BUDGET_MINUTES=87" in script
    assert "timeout --signal=TERM --kill-after=30 5220" in script


def test_short_budget_reserves_remaining_time_for_verification(monkeypatch) -> None:
    monkeypatch.setattr(remote.time, "time", lambda: 10000)
    provider = FakeProvider()
    provider.remaining_seconds = lambda name: 600  # type: ignore[attr-defined]
    remote.run_remote_job(provider, "dev", ["echo", "hi"])
    script = provider.job_calls[0]
    assert "VIDYAGYM_OPTIMIZE_UNTIL_EPOCH=10000" in script
    assert "VIDYAGYM_DEADLINE_EPOCH=10420" in script
