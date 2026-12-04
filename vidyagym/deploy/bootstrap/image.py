"""Phase 2: Bake & look up pre-provisioned private GCP images for ~60s VM startup."""

from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from vidyagym.deploy.config import DEFAULT_BAKED_IMAGE_FAMILY, ClusterSpec
from vidyagym.deploy.providers.base import ClusterProvider, ProviderError


class ImageBuildError(RuntimeError):
    """Raised when baking or resolving a private GCE image fails."""


class BakedImageInfo(BaseModel):
    """Metadata for a private pre-baked GCE image."""

    name: str
    family: str
    project: str
    image_id: str
    status: str = "READY"
    created_at: str | None = None
    disk_size_gb: int | None = None
    labels: dict[str, str] = {}


def resolve_gcp_project(explicit: str | None = None) -> str:
    """Resolve the active GCP project ID via explicit arg, env, gcloud, or ADC."""

    if explicit:
        return explicit
    for env_var in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    res = subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        capture_output=True,
        text=True,
        check=False,
    )
    val = res.stdout.strip()
    if res.returncode == 0 and val and val != "(unset)":
        return val
    try:
        import google.auth

        _, adc_project = google.auth.default()
        if adc_project:
            return str(adc_project)
    except Exception:
        pass
    raise ImageBuildError(
        "Could not determine GCP project ID. Pass `--project` or run `gcloud config set project <id>`."
    )


def _compute_client() -> Any:
    try:
        import google.auth
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise ImageBuildError(
            "Google Cloud Python SDKs are required for GCE image operations (`uv sync --extra gcp`)."
        ) from exc
    creds, _ = google.auth.default()
    return build("compute", "v1", credentials=creds, cache_discovery=False)


def _wait_zone_op(compute: Any, project: str, zone: str, op_name: str, timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        op = compute.zoneOperations().get(project=project, zone=zone, operation=op_name).execute()
        if op.get("status") == "DONE":
            if "error" in op:
                raise ImageBuildError(f"GCE zone operation {op_name} failed: {op['error']}")
            return
        time.sleep(3.0)
    raise ImageBuildError(f"Timed out waiting for GCE zone operation {op_name}")


def _wait_global_op(compute: Any, project: str, op_name: str, timeout: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        op = compute.globalOperations().get(project=project, operation=op_name).execute()
        if op.get("status") == "DONE":
            if "error" in op:
                raise ImageBuildError(f"GCE global operation {op_name} failed: {op['error']}")
            return
        time.sleep(5.0)
    raise ImageBuildError(f"Timed out waiting for GCE global operation {op_name}")


def _find_gce_instance(
    compute: Any,
    project: str,
    *,
    name_hint: str,
    zone_hint: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Locate the GCE VM instance corresponding to a SkyPilot cluster."""

    if zone_hint:
        resp = compute.instances().list(project=project, zone=zone_hint).execute()
        for inst in resp.get("items") or []:
            if name_hint in inst.get("name", ""):
                return zone_hint, inst

    agg = compute.instances().aggregatedList(project=project).execute()
    for zone_key, scoped in (agg.get("items") or {}).items():
        zone_name = zone_key.rsplit("/", 1)[-1]
        for inst in scoped.get("instances") or []:
            if name_hint in inst.get("name", ""):
                return zone_name, inst

    raise ImageBuildError(
        f"Could not find GCE instance matching {name_hint!r} in project {project!r}."
    )


def sanitize_vm_script() -> str:
    """Scrub secrets, tokens, logs, retail game data, and caches prior to baking an image.

    Preserves NVIDIA drivers, `/etc/X11/xorg.conf`, `fluxbox`, `umu-launcher`, `GE-Proton`,
    `steamrt4`, `~/vidyagym-venv`, and `vidyagym-capture`.
    """

    return "\n".join(
        [
            "set -euxo pipefail",
            # Stop running desktop daemons cleanly before snapshot
            "pkill -x fluxbox || true",
            "pulseaudio --kill 2>/dev/null || true",
            "sudo pkill -x Xorg || true",
            # Remove any secrets, tokens, retail game files, smoke artifacts, and caches
            "rm -rf ~/.config/vidyagym-infra ~/.config/gcloud ~/.aws",
            "rm -rf ~/.local/share/Steam/steamapps/common/* ~/.local/share/Steam/steamapps/appmanifest_*.acf",
            "rm -rf ~/.vidyagym-infra/smoke ~/.vidyagym-infra/logs ~/.vidyagym/prefixes/smoke*",
            "rm -rf ~/vidyagym-workspaces ~/shots /tmp/vg-* /tmp/xorg.log /tmp/fluxbox.log /tmp/d3d*.log",
            "rm -f ~/.bash_history",
            "sudo apt-get clean",
            "sync",
        ]
    )


def _slugify_image_name(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    return slug[:63]


def _info_from_gce_image(project: str, item: dict[str, Any]) -> BakedImageInfo:
    name = str(item["name"])
    return BakedImageInfo(
        name=name,
        family=str(item.get("family") or ""),
        project=project,
        image_id=f"projects/{project}/global/images/{name}",
        status=str(item.get("status") or "UNKNOWN"),
        created_at=item.get("creationTimestamp"),
        disk_size_gb=int(item["diskSizeGb"]) if item.get("diskSizeGb") else None,
        labels=dict(item.get("labels") or {}),
    )


def list_baked_images(
    *,
    project: str | None = None,
    family: str = DEFAULT_BAKED_IMAGE_FAMILY,
    compute: Any | None = None,
) -> list[BakedImageInfo]:
    """List private baked GCE images in `family`, newest first."""

    proj = resolve_gcp_project(project)
    client = compute or _compute_client()
    resp = (
        client.images()
        .list(project=proj, filter=f'family="{family}"')
        .execute()
    )
    items = resp.get("items") or []
    infos = [_info_from_gce_image(proj, item) for item in items]
    infos.sort(key=lambda i: i.created_at or "", reverse=True)
    return infos


def latest_baked_image(
    *,
    project: str | None = None,
    family: str = DEFAULT_BAKED_IMAGE_FAMILY,
    compute: Any | None = None,
) -> BakedImageInfo | None:
    """Return the latest READY private baked GCE image for `family`, if any."""

    for img in list_baked_images(project=project, family=family, compute=compute):
        if img.status == "READY":
            return img
    return None


def bake_gcp_image(
    provider: ClusterProvider,
    spec: ClusterSpec,
    *,
    image_name: str | None = None,
    family: str | None = None,
    project: str | None = None,
    warm_steamrt: bool = True,
    keep_builder_vm: bool = False,
    compute: Any | None = None,
) -> BakedImageInfo:
    """Provision a clean VM, sanitize secrets/caches, stop it, snapshot a private GCE image, and tear it down."""

    proj = resolve_gcp_project(project or spec.project)
    img_family = family or spec.baked_image_family or DEFAULT_BAKED_IMAGE_FAMILY
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    final_name = _slugify_image_name(image_name or f"{img_family}-{stamp}")
    builder_name = _slugify_image_name(f"vg-bake-{stamp}")

    builder_spec = spec.model_copy(
        update={
            "name": builder_name,
            "use_spot": False,
            "autostop": spec.autostop.model_copy(update={"idle_minutes": 45, "down": True}),
        }
    )

    client = compute or _compute_client()
    launched = False
    try:
        info = provider.up(builder_spec)
        launched = True

        # Optionally pre-warm steamrt4 inside umu-launcher so booted VMs skip the ~150MB runtime download
        if warm_steamrt:
            warm_res = provider.exec(
                builder_name,
                'source ~/.vidyagym-infra/env.sh && WINEPREFIX=~/.vidyagym/prefixes/warm GAMEID=0 umu-run cmd /c exit 0 || true; rm -rf ~/.vidyagym/prefixes/warm',
            )
            _ = warm_res

        # Scrub any secrets, tokens, game files, and temp caches before snapshotting
        san = provider.exec(builder_name, sanitize_vm_script())
        if not san.ok:
            raise ImageBuildError(f"Failed to sanitize builder VM {builder_name!r}: {san.stderr}")

        name_hint = info.cloud_instance_name or builder_name
        zone, instance = _find_gce_instance(
            client,
            proj,
            name_hint=name_hint,
            zone_hint=info.zone,
        )
        inst_name = str(instance["name"])
        boot_disk = next(
            (d["source"] for d in instance.get("disks") or [] if d.get("boot")),
            None,
        )
        if not boot_disk:
            raise ImageBuildError(f"Builder VM {inst_name!r} has no boot disk in GCE metadata")

        # Stop VM cleanly so filesystem is consistent for image creation
        stop_op = client.instances().stop(project=proj, zone=zone, instance=inst_name).execute()
        _wait_zone_op(client, proj, zone, stop_op["name"])

        labels = {
            "managed-by": "vidyagym-infra",
            "ge-proton": _slugify_image_name(spec.bootstrap.ge_proton_version),
            "nvidia-driver": _slugify_image_name(spec.bootstrap.nvidia_driver_version),
        }
        insert_body = {
            "name": final_name,
            "family": img_family,
            "sourceDisk": boot_disk,
            "description": (
                f"VidyaGym pre-baked Ubuntu 24.04 + NVIDIA {spec.bootstrap.nvidia_driver_version} "
                f"+ {spec.bootstrap.ge_proton_version} + umu {spec.bootstrap.umu_version}"
            ),
            "labels": labels,
        }
        img_op = client.images().insert(project=proj, body=insert_body).execute()
        _wait_global_op(client, proj, img_op["name"])

        created = client.images().get(project=proj, image=final_name).execute()
        return _info_from_gce_image(proj, created)
    except ProviderError:
        raise
    finally:
        if launched and not keep_builder_vm:
            provider.down(builder_name)
