"""Tests for Phase 2 private GCE image baking (`vidyagym.deploy.bootstrap.image`)."""

from __future__ import annotations

from typing import Any

from vidyagym.deploy.bootstrap.image import (
    bake_gcp_image,
    latest_baked_image,
    list_baked_images,
    sanitize_vm_script,
)
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import ClusterInfo, ExecResult


class FakeReq:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def execute(self) -> dict[str, Any]:
        return self._payload


class FakeCompute:
    def __init__(self) -> None:
        self.actions: list[str] = []
        self._images = [
            {
                "name": "vidyagym-l4-ubuntu2404-20261127-100000",
                "family": "vidyagym-l4-ubuntu2404",
                "status": "READY",
                "creationTimestamp": "2026-11-27T10:00:00Z",
                "diskSizeGb": "100",
            },
            {
                "name": "vidyagym-l4-ubuntu2404-20261128-090000",
                "family": "vidyagym-l4-ubuntu2404",
                "status": "READY",
                "creationTimestamp": "2026-11-28T09:00:00Z",
                "diskSizeGb": "100",
            },
        ]

    def instances(self) -> Any:
        parent = self

        class _Instances:
            def list(self, **kwargs: Any) -> FakeReq:
                return FakeReq(
                    {
                        "items": [
                            {
                                "name": "vg-bake-vm-head",
                                "disks": [
                                    {
                                        "boot": True,
                                        "source": "projects/vidyagym/zones/us-central1-a/disks/vg-bake-vm-head",
                                    }
                                ],
                            }
                        ]
                    }
                )

            def stop(self, **kwargs: Any) -> FakeReq:
                parent.actions.append(f"stop:{kwargs['instance']}")
                return FakeReq({"name": "op-stop"})

        return _Instances()

    def zoneOperations(self) -> Any:
        return type(
            "_Z",
            (),
            {"get": lambda self, **kw: FakeReq({"status": "DONE"})},
        )()

    def globalOperations(self) -> Any:
        return type(
            "_G",
            (),
            {"get": lambda self, **kw: FakeReq({"status": "DONE"})},
        )()

    def images(self) -> Any:
        parent = self

        class _Images:
            def list(self, **kwargs: Any) -> FakeReq:
                return FakeReq({"items": list(parent._images)})

            def insert(self, **kwargs: Any) -> FakeReq:
                body = kwargs["body"]
                parent.actions.append(f"insert:{body['name']}:{body['family']}")
                parent._images.append(
                    {
                        "name": body["name"],
                        "family": body["family"],
                        "status": "READY",
                        "creationTimestamp": "2026-11-28T12:00:00Z",
                        "diskSizeGb": "100",
                        "labels": body.get("labels", {}),
                    }
                )
                return FakeReq({"name": "op-insert"})

            def get(self, **kwargs: Any) -> FakeReq:
                item = next(i for i in parent._images if i["name"] == kwargs["image"])
                return FakeReq(item)

        return _Images()


def test_sanitize_script_removes_secrets_and_retail_games() -> None:
    script = sanitize_vm_script()
    assert "~/.config/vidyagym-infra" in script
    assert "~/.config/gcloud" in script
    assert "steamapps/common" in script
    assert "apt-get clean" in script


def test_list_and_latest_baked_images() -> None:
    compute = FakeCompute()
    imgs = list_baked_images(project="vidyagym", compute=compute)
    assert len(imgs) == 2
    assert imgs[0].name == "vidyagym-l4-ubuntu2404-20261128-090000"

    latest = latest_baked_image(project="vidyagym", compute=compute)
    assert latest is not None
    assert latest.image_id == "projects/vidyagym/global/images/vidyagym-l4-ubuntu2404-20261128-090000"


def test_bake_gcp_image_sanitizes_snapshots_and_tears_down_builder() -> None:
    compute = FakeCompute()
    torn_down: list[str] = []
    execs: list[str] = []

    class FakeProvider:
        def up(self, spec: ClusterSpec, *, no_setup: bool = False) -> ClusterInfo:
            return ClusterInfo(
                name=spec.name,
                status="UP",
                cloud="GCP",
                region="us-central1",
                zone="us-central1-a",
                cloud_instance_name="vg-bake-vm-head",
            )

        def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
            execs.append(command)
            return ExecResult(returncode=0, stdout="", stderr="")

        def down(self, name: str) -> None:
            torn_down.append(name)

    spec = ClusterSpec(name="dev", project="vidyagym")
    img = bake_gcp_image(
        FakeProvider(),  # type: ignore[arg-type]
        spec,
        image_name="vg-baked-test",
        project="vidyagym",
        compute=compute,
    )

    assert img.name == "vg-baked-test"
    assert img.image_id == "projects/vidyagym/global/images/vg-baked-test"
    assert "stop:vg-bake-vm-head" in compute.actions
    assert "insert:vg-baked-test:vidyagym-l4-ubuntu2404" in compute.actions
    assert any("steamapps/common" in cmd for cmd in execs)
    assert len(torn_down) == 1
