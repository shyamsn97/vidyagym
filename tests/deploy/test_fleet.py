"""Tests for Phase 3 multi-instance GPU pools, managed spot fleets, and secondary providers."""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from vidyagym.deploy import fleet
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import ExecResult, ProviderError
from vidyagym.deploy.providers.gcp_windows import GcpWindowsProvider
from vidyagym.deploy.providers.modal_provider import ModalProvider


def test_gpu_pool_slots_and_supervisor_script_syntax() -> None:
    spec = fleet.GpuPoolSpec(
        pool_name="rollouts",
        instances=4,
        base_display=0,
        base_port=7800,
        command_template="vidyagym play sts2/boss_fight --port {port}",
    )
    slots = spec.build_slots()
    assert len(slots) == 4
    assert [s.display for s in slots] == [":0", ":1", ":2", ":3"]
    assert [s.bridge_port for s in slots] == [7800, 7801, 7802, 7803]
    assert len({s.wine_prefix for s in slots}) == 4
    assert len({s.state_dir for s in slots}) == 4

    script = fleet.render_pool_supervisor_script(spec)
    # Generated Python supervisor must parse cleanly
    ast.parse(script)


def test_gpu_pool_start_status_stop() -> None:
    execs: list[str] = []

    class FakeProvider:
        def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
            execs.append(command)
            if ".status.json" in command:
                return ExecResult(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "pool_name": "p1",
                            "supervisor_pid": 9001,
                            "running": True,
                            "slots": [
                                {
                                    "index": 0,
                                    "display": ":0",
                                    "bridge_port": 7800,
                                    "pid": 9010,
                                    "alive": True,
                                    "port_open": True,
                                    "restarts": 0,
                                }
                            ],
                        }
                    ),
                    stderr="",
                )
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
            return None

    prov = FakeProvider()
    st = fleet.start_gpu_pool(
        prov,  # type: ignore[arg-type]
        "dev",
        fleet.GpuPoolSpec(pool_name="p1", instances=1, command_template="echo {slot}"),
    )
    assert st.running is True
    assert st.supervisor_pid == 9001
    assert st.slots[0].alive is True

    fleet.stop_gpu_pool(prov, "dev", "p1")  # type: ignore[arg-type]
    assert any("kill" in c and "p1.pid" in c for c in execs)


def test_managed_spot_fleet_fanout_and_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_vg = tmp_path / "vidyagym"
    (fake_vg / "vidyagym").mkdir(parents=True)
    (fake_vg / "pyproject.toml").write_text("[project]\nname='vidyagym'\n", encoding="utf-8")

    launched_tasks: list[dict[str, Any]] = []

    class FakeSky:
        def Resources(self, **kwargs: Any) -> dict[str, Any]:
            return kwargs

        def Task(self, **kwargs: Any) -> dict[str, Any]:
            return kwargs

        def stream_and_get(self, req_id: str) -> Any:
            if req_id.startswith("launch-"):
                return ([int(req_id.split("-")[1])], None)
            return None

        def get(self, req_id: str) -> Any:
            if req_id == "queue":
                return [
                    SimpleNamespace(
                        job_id=101,
                        job_name="eval-w0",
                        status=SimpleNamespace(name="RUNNING"),
                        resources="1x GCP(L4:1, spot)",
                        recovery_count=1,
                    )
                ]
            return None

    class FakeJobs:
        def launch(self, task: Any, name: str | None = None) -> str:
            launched_tasks.append({"name": name, "task": task})
            return f"launch-{100 + len(launched_tasks)}"

        def queue(self, **kwargs: Any) -> str:
            return "queue"

        def cancel(self, **kwargs: Any) -> str:
            return "cancel"

    monkeypatch.setattr(fleet, "_import_sky_jobs", lambda: (FakeSky(), FakeJobs()))

    cluster_spec = ClusterSpec(
        name="spot",
        bootstrap={"vidyagym": {"mode": "local", "path": fake_vg}},
    )
    fleet_spec = fleet.ManagedFleetSpec(
        name="eval",
        command="vidyagym qualify sts2/boss_fight",
        num_workers=3,
        gcs_output_uri="gs://vidyagym-private/rollouts/eval",
    )
    ids = fleet.launch_managed_fleet(cluster_spec, fleet_spec, use_baked_image=True)
    assert ids == [101, 102, 103]
    assert len(launched_tasks) == 3
    assert launched_tasks[0]["task"]["resources"]["use_spot"] is True
    assert launched_tasks[0]["task"]["setup"] is None
    assert "VIDYAGYM_WORKER_ID=2" in launched_tasks[2]["task"]["run"]
    assert "gs://vidyagym-private/rollouts/eval/worker-2/" in launched_tasks[2]["task"]["run"]

    q = fleet.managed_fleet_queue()
    assert len(q) == 1
    assert q[0].job_id == 101
    assert q[0].recoveries == 1

    fleet.cancel_managed_fleet(name="eval-w0")


def test_modal_provider_guardrails_and_wsi(tmp_path: Path) -> None:
    from vidyagym.deploy.providers.modal_provider import _normalize_modal_gpu

    assert _normalize_modal_gpu("L4:1") == "L4"
    assert _normalize_modal_gpu("A10G:2") == "A10G:2"
    assert _normalize_modal_gpu("cpu") is None

    mp = ModalProvider(state_file=tmp_path / "modal.json")
    report = mp.check()
    wsi = next((c for c in report.checks if c.name == "vulkan_x11_shm_wsi"), None)
    assert wsi is not None and wsi.ok

    with pytest.raises(ProviderError, match="do not expose direct SSH"):
        mp.ssh_target("box")
    with pytest.raises(ProviderError, match="No Modal sandbox tracked"):
        mp.rsync("box", "a", "b", direction="up")


def test_gcp_windows_provider_up_status_down() -> None:
    created: dict[str, Any] = {}

    class FakeReq:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def execute(self) -> dict[str, Any]:
            return self._payload

    class FakeCompute:
        def instances(self) -> Any:
            class _I:
                def insert(self, **kwargs: Any) -> FakeReq:
                    created.update(kwargs["body"])
                    return FakeReq({"name": "op-1"})

                def get(self, **kwargs: Any) -> FakeReq:
                    return FakeReq(
                        {
                            "name": kwargs["instance"],
                            "status": "RUNNING",
                            "machineType": "zones/us-central1-a/machineTypes/g2-standard-4",
                            "labels": {"vidyagym-infra": "windows", "vg-name": "anticheat"},
                            "networkInterfaces": [
                                {"accessConfigs": [{"natIP": "34.55.66.77"}]}
                            ],
                        }
                    )

                def aggregatedList(self, **kwargs: Any) -> FakeReq:
                    return FakeReq(
                        {
                            "items": {
                                "zones/us-central1-a": {
                                    "instances": [
                                        {
                                            "name": "vg-win-anticheat",
                                            "status": "RUNNING",
                                            "machineType": "zones/us-central1-a/machineTypes/g2-standard-4",
                                            "labels": {
                                                "vidyagym-infra": "windows",
                                                "vg-name": "anticheat",
                                            },
                                            "networkInterfaces": [
                                                {"accessConfigs": [{"natIP": "34.55.66.77"}]}
                                            ],
                                        }
                                    ]
                                }
                            }
                        }
                    )

                def delete(self, **kwargs: Any) -> FakeReq:
                    return FakeReq({"name": "op-del"})

            return _I()

        def zoneOperations(self) -> Any:
            return type("_Z", (), {"get": lambda self, **kw: FakeReq({"status": "DONE"})})()

    prov = GcpWindowsProvider(compute=FakeCompute())
    spec = ClusterSpec(
        name="anticheat",
        provider="gcp-windows",
        project="vidyagym",
        zone="us-central1-a",
    )
    info = prov.up(spec)
    assert info.status == "UP"
    assert info.head_ip == "34.55.66.77"
    assert created["name"] == "vg-win-anticheat"

    listed = prov.status()
    assert len(listed) == 1
    assert listed[0].name == "anticheat"
    prov.down("anticheat")
