"""Phase 3 fallback provider: Direct GCE Windows GPU VM launcher via Compute Engine v1 API.

Use ONLY for games genuinely blocked by Proton (e.g., kernel anti-cheat). Default to
`SkyPilotProvider` on Linux GCP L4 everywhere else.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.config import ClusterSpec
from vidyagym.deploy.providers.base import (
    CheckItem,
    CheckReport,
    ClusterInfo,
    ExecResult,
    JobResult,
    ProviderError,
)


def _gce_helpers() -> tuple[Any, Any, Any]:
    from vidyagym.deploy.bootstrap.image import (
        _compute_client,
        _wait_zone_op,
        resolve_gcp_project,
    )

    return _compute_client, _wait_zone_op, resolve_gcp_project

DEFAULT_WINDOWS_IMAGE = "projects/windows-cloud/global/images/family/windows-2022"
DEFAULT_WINDOWS_ZONE = "us-central1-a"
MANAGED_LABEL_KEY = "vidyagym-infra"
MANAGED_LABEL_VAL = "windows"


def _windows_startup_ps1(idle_minutes: int) -> str:
    """PowerShell startup script enabling OpenSSH Server and scheduled idle shutdown."""

    return f"""
$ErrorActionPreference = 'Continue'
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType 'Automatic'
New-NetFirewallRule -Name sshd -DisplayName 'OpenSSH Server (sshd)' -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -ErrorAction SilentlyContinue
# Safety guardrail: auto-shutdown after configured idle/runtime window if unmanaged
shutdown /s /t {max(600, idle_minutes * 60)}
""".strip()


class GcpWindowsProvider:
    """Direct GCE Windows GPU VM provider using pure Python `googleapiclient`."""

    def __init__(self, *, compute: Any | None = None) -> None:
        self._compute = compute

    def _client(self) -> Any:
        compute_client, _, _ = _gce_helpers()
        return self._compute or compute_client()

    def check(self, project: str | None = None) -> CheckReport:
        _, _, resolve_gcp_project = _gce_helpers()
        checks: list[CheckItem] = []
        try:
            proj = resolve_gcp_project(project)
            checks.append(CheckItem(name="gcp_project", ok=True, detail=f"project={proj}"))
        except Exception as exc:
            checks.append(CheckItem(name="gcp_project", ok=False, detail=str(exc)))
            return CheckReport(checks=checks)

        try:
            self._client()
            checks.append(CheckItem(name="gcp_compute_api", ok=True, detail="compute v1 ready"))
        except Exception as exc:
            checks.append(
                CheckItem(
                    name="gcp_compute_api",
                    ok=False,
                    detail=str(exc),
                    fix="uv sync --extra gcp && gcloud auth application-default login",
                )
            )
        return CheckReport(checks=checks)

    def _instance_name(self, name: str) -> str:
        clean = name.lower().replace("_", "-")
        return clean if clean.startswith("vg-win-") else f"vg-win-{clean}"

    def up(self, spec: ClusterSpec, *, no_setup: bool = False) -> ClusterInfo:
        _, wait_zone_op, resolve_gcp_project = _gce_helpers()
        proj = resolve_gcp_project(spec.project)
        zone = spec.zone or DEFAULT_WINDOWS_ZONE
        inst_name = self._instance_name(spec.name)
        image_src = spec.image_id if "windows" in spec.image_id.lower() else DEFAULT_WINDOWS_IMAGE

        machine_type = f"zones/{zone}/machineTypes/g2-standard-4"
        body: dict[str, Any] = {
            "name": inst_name,
            "machineType": machine_type,
            "labels": {MANAGED_LABEL_KEY: MANAGED_LABEL_VAL, "vg-name": spec.name.lower()},
            "disks": [
                {
                    "boot": True,
                    "autoDelete": True,
                    "initializeParams": {
                        "sourceImage": image_src,
                        "diskSizeGb": str(spec.disk_size),
                        "diskType": f"zones/{zone}/diskTypes/pd-balanced",
                    },
                }
            ],
            "networkInterfaces": [
                {
                    "network": "global/networks/default",
                    "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}],
                }
            ],
            "scheduling": {
                "onHostMaintenance": "TERMINATE",
                "automaticRestart": not spec.use_spot,
                **({"provisioningModel": "SPOT", "instanceTerminationAction": "DELETE"} if spec.use_spot else {}),
            },
            "metadata": {
                "items": [
                    {"key": "enable-windows-ssh", "value": "TRUE"},
                    *(
                        []
                        if no_setup
                        else [
                            {
                                "key": "windows-startup-script-ps1",
                                "value": _windows_startup_ps1(spec.autostop.idle_minutes),
                            }
                        ]
                    ),
                ]
            },
        }

        client = self._client()
        op = client.instances().insert(project=proj, zone=zone, body=body).execute()
        wait_zone_op(client, proj, zone, op["name"])
        inst = client.instances().get(project=proj, zone=zone, instance=inst_name).execute()
        return self._to_cluster_info(spec.name, zone, inst)

    def _to_cluster_info(self, logical_name: str, zone: str, inst: dict[str, Any]) -> ClusterInfo:
        nat_ip: str | None = None
        for nic in inst.get("networkInterfaces") or []:
            for ac in nic.get("accessConfigs") or []:
                if ac.get("natIP"):
                    nat_ip = str(ac["natIP"])
                    break
        status_raw = str(inst.get("status") or "UNKNOWN")
        status = "UP" if status_raw == "RUNNING" else status_raw
        return ClusterInfo(
            name=logical_name,
            status=status,
            cloud="GCP-Windows",
            region=zone.rsplit("-", 1)[0],
            zone=zone,
            accelerators="L4:1",
            head_ip=nat_ip,
            resources=str(inst.get("machineType", "")).rsplit("/", 1)[-1],
            cloud_instance_name=str(inst.get("name") or ""),
        )

    def _locate(self, name: str, *, project: str | None = None) -> tuple[str, str, dict[str, Any]]:
        _, _, resolve_gcp_project = _gce_helpers()
        proj = resolve_gcp_project(project)
        inst_name = self._instance_name(name)
        client = self._client()
        agg = client.instances().aggregatedList(
            project=proj,
            filter=f"labels.{MANAGED_LABEL_KEY}={MANAGED_LABEL_VAL}",
        ).execute()
        for zone_key, scoped in (agg.get("items") or {}).items():
            zone = zone_key.rsplit("/", 1)[-1]
            for inst in scoped.get("instances") or []:
                if inst.get("name") == inst_name or (inst.get("labels") or {}).get("vg-name") == name.lower():
                    return proj, zone, inst
        raise ProviderError(f"Windows VM {name!r} ({inst_name}) not found in GCP project {proj!r}")

    def down(self, name: str) -> None:
        _, wait_zone_op, _ = _gce_helpers()
        proj, zone, inst = self._locate(name)
        client = self._client()
        op = client.instances().delete(project=proj, zone=zone, instance=inst["name"]).execute()
        wait_zone_op(client, proj, zone, op["name"])

    def status(self, name: str | None = None, *, refresh: bool = True) -> list[ClusterInfo]:
        _, _, resolve_gcp_project = _gce_helpers()
        proj = resolve_gcp_project()
        client = self._client()
        agg = client.instances().aggregatedList(
            project=proj,
            filter=f"labels.{MANAGED_LABEL_KEY}={MANAGED_LABEL_VAL}",
        ).execute()
        results: list[ClusterInfo] = []
        for zone_key, scoped in (agg.get("items") or {}).items():
            zone = zone_key.rsplit("/", 1)[-1]
            for inst in scoped.get("instances") or []:
                logical = str((inst.get("labels") or {}).get("vg-name") or inst["name"])
                if name and logical != name and inst["name"] != self._instance_name(name):
                    continue
                results.append(self._to_cluster_info(logical, zone, inst))
        return results

    def exec(
        self,
        name: str,
        command: str,
        *,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        target = self.ssh_target(name)
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", target, command],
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
        res = self.exec(name, f"powershell -NoProfile -Command {shlex.quote(script)}", env=env)
        return JobResult(
            job_id=None,
            status="SUCCEEDED" if res.ok else "FAILED",
            output=res.stdout + res.stderr if capture_output else "",
            exit_code=res.returncode,
        )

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
        cmd = ["scp", "-r"]
        cmd.extend([src, f"{target}:{dst}"] if direction == "up" else [f"{target}:{src}", dst])
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise ProviderError(f"scp ({direction}) failed with exit code {res.returncode}")

    def ssh_target(self, name: str) -> str:
        _, _, inst = self._locate(name)
        for nic in inst.get("networkInterfaces") or []:
            for ac in nic.get("accessConfigs") or []:
                if ac.get("natIP"):
                    return str(ac["natIP"])
        raise ProviderError(f"Windows VM {name!r} has no external IP")

    def set_autostop(self, name: str, idle_minutes: int, *, down: bool = True) -> None:
        res = self.exec(name, f"shutdown /a & shutdown /s /t {max(60, idle_minutes * 60)}")
        if not res.ok:
            raise ProviderError(f"Failed to update Windows shutdown timer: {res.stderr}")
