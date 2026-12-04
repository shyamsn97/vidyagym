"""SkyPilot Python SDK provider implementation."""

from __future__ import annotations

import io
import json
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.bootstrap.render import (
    REMOTE_BOOTSTRAP_DIR,
    resources_dict,
    stage_bootstrap,
)
from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import (
    CheckItem,
    CheckReport,
    ClusterInfo,
    ExecResult,
    JobResult,
    ProviderError,
)


class _TeeStream(io.TextIOBase):
    """Stream SkyPilot output to the terminal while capturing it in memory."""

    def __init__(self, primary: io.TextIOBase, buffer: io.StringIO) -> None:
        self._primary = primary
        self._buffer = buffer

    def write(self, s: str) -> int:
        self._buffer.write(s)
        self._primary.write(s)
        self._primary.flush()
        return len(s)

    def flush(self) -> None:
        self._primary.flush()


def _import_sky() -> Any:
    try:
        import sky
    except ImportError as exc:
        raise ProviderError(
            "SkyPilot is not installed. Install with: `uv sync --extra gcp`"
        ) from exc
    return sky


def _cluster_info_from_response(record: Any) -> ClusterInfo:
    """Convert a SkyPilot `StatusResponse` (or dict) into `ClusterInfo`."""

    def _field(key: str, default: Any = None) -> Any:
        if isinstance(record, dict):
            return record.get(key, default)
        return getattr(record, key, default)

    status = _field("status", "UNKNOWN")
    status_str = status.name if hasattr(status, "name") else str(status)

    handle = _field("handle")
    head_ip = getattr(handle, "head_ip", None) if handle is not None else None
    launched_resources = getattr(handle, "launched_resources", None) if handle is not None else None
    zone = getattr(launched_resources, "zone", None) if launched_resources is not None else None

    accelerators = _field("accelerators")
    if isinstance(accelerators, dict):
        accel_str = ", ".join(f"{k}:{v}" for k, v in accelerators.items()) or None
    else:
        accel_str = str(accelerators) if accelerators else None

    autostop = _field("autostop")
    autostop_minutes = autostop if isinstance(autostop, int) and autostop >= 0 else None

    return ClusterInfo(
        name=str(_field("name", "")),
        status=status_str,
        cloud=_field("cloud"),
        region=_field("region"),
        zone=zone,
        accelerators=accel_str,
        head_ip=head_ip,
        autostop_minutes=autostop_minutes,
        to_down=_field("to_down"),
        resources=_field("resources_str"),
        cloud_instance_name=_field("cluster_name_on_cloud"),
    )


class SkyPilotProvider:
    """`ClusterProvider` backed directly by the SkyPilot Python SDK (`import sky`)."""

    def check(self, project: str | None = None) -> CheckReport:
        checks: list[CheckItem] = []

        # 1. gcloud CLI
        gcloud_bin = shutil.which("gcloud")
        if gcloud_bin:
            checks.append(CheckItem(name="gcloud", ok=True, detail=gcloud_bin))
        else:
            checks.append(
                CheckItem(
                    name="gcloud",
                    ok=False,
                    detail="gcloud CLI not found on PATH",
                    fix="brew install --cask gcloud-cli",
                )
            )

        # 2. Active GCP project
        active_project: str | None = None
        if gcloud_bin:
            res = subprocess.run(
                [gcloud_bin, "config", "get-value", "project"],
                capture_output=True,
                text=True,
                check=False,
            )
            val = res.stdout.strip()
            if res.returncode == 0 and val and val != "(unset)":
                active_project = val
                if project and active_project != project:
                    checks.append(
                        CheckItem(
                            name="gcp_project",
                            ok=False,
                            detail=f"active gcloud project is {active_project!r}, config expects {project!r}",
                            fix=f"gcloud config set project {project}",
                        )
                    )
                else:
                    checks.append(
                        CheckItem(name="gcp_project", ok=True, detail=f"project={active_project}")
                    )
            else:
                checks.append(
                    CheckItem(
                        name="gcp_project",
                        ok=False,
                        detail="no active gcloud project configured",
                        fix="gcloud config set project <your-project-id>",
                    )
                )

        # 3. SkyPilot Python SDK + GCP credentials
        try:
            sky = _import_sky()
            from sky.client import sdk as sky_sdk

            req_id = sky_sdk.check(("gcp",), verbose=False)
            enabled_map = sky.get(req_id) or {}
            gcp_caps: list[str] = []
            for clouds in enabled_map.values():
                if isinstance(clouds, dict):
                    for cloud_name, caps in clouds.items():
                        if cloud_name.lower() == "gcp":
                            gcp_caps.extend(caps or [])
            if gcp_caps:
                checks.append(
                    CheckItem(
                        name="skypilot_gcp",
                        ok=True,
                        detail=f"skypilot {sky.__version__}; enabled: {', '.join(sorted(set(gcp_caps)))}",
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        name="skypilot_gcp",
                        ok=False,
                        detail="SkyPilot reports GCP is not enabled",
                        fix="gcloud auth application-default login && sky check gcp",
                    )
                )
        except Exception as exc:
            checks.append(
                CheckItem(
                    name="skypilot_gcp",
                    ok=False,
                    detail=f"SkyPilot check failed: {exc}",
                    fix="uv sync --extra gcp && gcloud auth application-default login",
                )
            )

        # 4. GCP L4 GPU quota check (best-effort across regions)
        if gcloud_bin and active_project:
            res = subprocess.run(
                [
                    gcloud_bin,
                    "compute",
                    "regions",
                    "list",
                    "--project",
                    active_project,
                    "--format=json(name,quotas)",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                try:
                    regions = json.loads(res.stdout or "[]")
                    l4_regions: list[str] = []
                    for reg in regions:
                        for q in reg.get("quotas") or []:
                            if q.get("metric") == "NVIDIA_L4_GPUS" and float(q.get("limit", 0)) >= 1:
                                l4_regions.append(f"{reg['name']}={int(q['limit'])}")
                    if l4_regions:
                        preview = ", ".join(l4_regions[:5])
                        suffix = f" (+{len(l4_regions) - 5} more)" if len(l4_regions) > 5 else ""
                        checks.append(
                            CheckItem(
                                name="gcp_l4_quota",
                                ok=True,
                                detail=f"NVIDIA_L4_GPUS quota in {len(l4_regions)} region(s): {preview}{suffix}",
                            )
                        )
                    else:
                        checks.append(
                            CheckItem(
                                name="gcp_l4_quota",
                                ok=False,
                                detail=f"no region in project {active_project!r} has NVIDIA_L4_GPUS quota >= 1",
                                fix="Request NVIDIA_L4_GPUS quota in GCP Console > IAM & Admin > Quotas",
                            )
                        )
                except Exception as exc:
                    checks.append(
                        CheckItem(
                            name="gcp_l4_quota",
                            ok=False,
                            detail=f"failed to parse GCP quota response: {exc}",
                        )
                    )
            else:
                checks.append(
                    CheckItem(
                        name="gcp_l4_quota",
                        ok=False,
                        detail=res.stderr.strip() or "failed to query GCP compute regions",
                        fix="Ensure Compute Engine API is enabled and gcloud is authenticated",
                    )
                )

        return CheckReport(checks=checks)

    def up(
        self,
        spec: ClusterSpec,
        *,
        no_setup: bool = False,
    ) -> ClusterInfo:
        sky = _import_sky()
        with stage_bootstrap(spec) as staged:
            resources = sky.Resources(**resources_dict(spec))
            task = sky.Task(
                name=f"vidyagym-{spec.name}",
                setup=staged.setup,
                run=f"bash {REMOTE_BOOTSTRAP_DIR}/display.sh",
                envs=staged.envs,
                file_mounts=staged.file_mounts,
                resources=resources,
            )
            req_id = sky.launch(
                task,
                cluster_name=spec.name,
                retry_until_up=spec.retry_until_up,
                idle_minutes_to_autostop=spec.autostop.idle_minutes,
                down=spec.autostop.down,
                no_setup=no_setup,
            )
            job_id, _handle = sky.stream_and_get(req_id)
            if job_id is not None:
                exit_code = int(sky.tail_logs(spec.name, job_id, follow=True) or 0)
                if exit_code != 0:
                    raise ProviderError(
                        f"Bootstrap job {job_id} on cluster {spec.name!r} failed with exit code {exit_code}"
                    )

        clusters = self.status(spec.name, refresh=True)
        if not clusters:
            raise ProviderError(f"Cluster {spec.name!r} was launched but not found in status")
        return clusters[0]

    def down(self, name: str) -> None:
        sky = _import_sky()
        req_id = sky.down(name)
        sky.stream_and_get(req_id)

    def status(
        self,
        name: str | None = None,
        *,
        refresh: bool = True,
    ) -> list[ClusterInfo]:
        sky = _import_sky()
        mode = sky.StatusRefreshMode.AUTO if refresh else sky.StatusRefreshMode.NONE
        req_id = sky.status(cluster_names=[name] if name else None, refresh=mode)
        records = sky.get(req_id) or []
        return [_cluster_info_from_response(r) for r in records]

    def exec(
        self,
        name: str,
        command: str,
        *,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        target = self.ssh_target(name)
        remote_cmd = command
        if env:
            exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
            remote_cmd = f"env {exports} bash -lc {shlex.quote(command)}"
        else:
            remote_cmd = f"bash -lc {shlex.quote(command)}"
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", target, remote_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        return ExecResult(returncode=res.returncode, stdout=res.stdout, stderr=res.stderr)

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
        sky = _import_sky()
        task = sky.Task(
            name=f"vidyagym-job-{name}",
            run=script,
            workdir=str(workdir) if workdir is not None else None,
            envs=env,
            file_mounts=file_mounts,
        )
        req_id = sky.exec(task, cluster_name=name)
        job_id, _handle = sky.stream_and_get(req_id)

        output = ""
        exit_code = 0
        if job_id is not None:
            if capture_output:
                buf = io.StringIO()
                tee = _TeeStream(sys.stdout, buf)
                exit_code = int(
                    sky.tail_logs(name, job_id, follow=True, output_stream=tee) or 0
                )
                output = buf.getvalue()
            else:
                exit_code = int(sky.tail_logs(name, job_id, follow=True) or 0)

        status = "SUCCEEDED" if exit_code == 0 else "FAILED"
        return JobResult(job_id=job_id, status=status, output=output, exit_code=exit_code)

    def rsync(
        self,
        name: str,
        src: str,
        dst: str,
        *,
        direction: Literal["up", "down"],
        excludes: Sequence[str] = (),
    ) -> None:
        target = self.ssh_target(name)
        cmd = ["rsync", "-az"]
        for pattern in excludes:
            cmd.extend(["--exclude", pattern])
        if direction == "up":
            cmd.extend([src, f"{target}:{dst}"])
        else:
            cmd.extend([f"{target}:{src}", dst])
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise ProviderError(
                f"rsync ({direction}) failed with exit code {res.returncode}: {' '.join(cmd)}"
            )

    def ssh_target(self, name: str) -> str:
        """Return the SSH alias configured by SkyPilot in `~/.ssh/config`."""

        return name

    def set_autostop(
        self,
        name: str,
        idle_minutes: int,
        *,
        down: bool = True,
    ) -> None:
        sky = _import_sky()
        req_id = sky.autostop(name, idle_minutes=idle_minutes, down=down)
        sky.get(req_id)
