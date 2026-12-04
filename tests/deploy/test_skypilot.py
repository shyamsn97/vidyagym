"""Unit tests for `SkyPilotProvider` Python SDK wiring and CLI helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vidyagym.deploy.cli import _parse_smoke_json
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers import skypilot as sp


class FakeSky:
    """In-memory stub of the `sky` Python SDK."""

    __version__ = "0.14.3"

    class StatusRefreshMode:
        AUTO = "AUTO"
        NONE = "NONE"

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.tail_output = 'line 1\nVIDYAGYM_SMOKE_JSON={"ok": true, "checks": []}\n'
        self.tail_exit_code = 0

    def Resources(self, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "Resources", **kwargs}

    def Task(self, **kwargs: Any) -> dict[str, Any]:
        return {"kind": "Task", **kwargs}

    def launch(self, task: Any, **kwargs: Any) -> str:
        self.calls.append(("launch", {"task": task, **kwargs}))
        return "req-launch"

    def exec(self, task: Any, **kwargs: Any) -> str:
        self.calls.append(("exec", {"task": task, **kwargs}))
        return "req-exec"

    def down(self, cluster_name: str, **kwargs: Any) -> str:
        self.calls.append(("down", {"cluster_name": cluster_name, **kwargs}))
        return "req-down"

    def status(self, cluster_names: list[str] | None = None, **kwargs: Any) -> str:
        self.calls.append(("status", {"cluster_names": cluster_names, **kwargs}))
        return "req-status"

    def autostop(self, cluster_name: str, **kwargs: Any) -> str:
        self.calls.append(("autostop", {"cluster_name": cluster_name, **kwargs}))
        return "req-autostop"

    def stream_and_get(self, req_id: str) -> Any:
        if req_id == "req-exec":
            return (7, SimpleNamespace(head_ip="34.1.2.3"))
        if req_id == "req-launch":
            return (1, SimpleNamespace(head_ip="34.1.2.3"))
        return None

    def get(self, req_id: str) -> Any:
        if req_id == "req-status":
            return [
                SimpleNamespace(
                    name="dev",
                    status=SimpleNamespace(name="UP"),
                    cloud="GCP",
                    region="us-central1",
                    accelerators={"L4": 1},
                    handle=SimpleNamespace(head_ip="34.1.2.3"),
                    autostop=30,
                    to_down=True,
                    resources_str="1x GCP(g2-standard-4, {'L4': 1})",
                )
            ]
        return None

    def tail_logs(
        self,
        cluster_name: str,
        job_id: int | None,
        follow: bool = True,
        output_stream: Any = None,
    ) -> int:
        self.calls.append(("tail_logs", {"cluster_name": cluster_name, "job_id": job_id}))
        if output_stream is not None:
            output_stream.write(self.tail_output)
        return self.tail_exit_code


def test_up_status_job_autostop_down(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_sky = FakeSky()
    monkeypatch.setattr(sp, "_import_sky", lambda: fake_sky)

    fake_vg = tmp_path / "vidyagym"
    (fake_vg / "vidyagym").mkdir(parents=True)
    (fake_vg / "pyproject.toml").write_text("[project]\nname='vidyagym'\n", encoding="utf-8")

    spec = ClusterSpec(
        name="dev",
        bootstrap={"vidyagym": {"mode": "local", "path": fake_vg}},
    )
    provider = sp.SkyPilotProvider()

    info = provider.up(spec)
    assert info.name == "dev"
    assert info.status == "UP"
    assert info.head_ip == "34.1.2.3"
    assert info.to_down is True

    launch_call = next(c[1] for c in fake_sky.calls if c[0] == "launch")
    assert launch_call["cluster_name"] == "dev"
    assert launch_call["idle_minutes_to_autostop"] == 30
    assert launch_call["down"] is True

    job = provider.launch_job("dev", "bash smoke.sh", capture_output=True)
    assert job.ok
    assert job.job_id == 7
    assert _parse_smoke_json(job.output) == {"ok": True, "checks": []}

    provider.set_autostop("dev", 15, down=True)
    autostop_call = next(c[1] for c in fake_sky.calls if c[0] == "autostop")
    assert autostop_call == {"cluster_name": "dev", "idle_minutes": 15, "down": True}

    provider.down("dev")
    down_call = next(c[1] for c in fake_sky.calls if c[0] == "down")
    assert down_call["cluster_name"] == "dev"
