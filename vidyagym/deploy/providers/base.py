"""Cloud-agnostic cluster provider protocol and result models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from vidyagym.deploy.config import ClusterSpec


class ProviderError(RuntimeError):
    """Raised when a cloud provider operation fails."""


class CheckItem(BaseModel):
    """One local/cloud readiness check."""

    name: str
    ok: bool
    detail: str
    fix: str | None = None


class CheckReport(BaseModel):
    """Aggregate readiness report returned by `provider.check()`."""

    checks: list[CheckItem] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


class ClusterInfo(BaseModel):
    """Snapshot of a provisioned or stopped cluster."""

    name: str
    status: str
    cloud: str | None = None
    region: str | None = None
    zone: str | None = None
    accelerators: str | None = None
    head_ip: str | None = None
    autostop_minutes: int | None = None
    to_down: bool | None = None
    resources: str | None = None
    cloud_instance_name: str | None = None


class ExecResult(BaseModel):
    """Result of running a quick SSH command on a cluster."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class JobResult(BaseModel):
    """Result of running a tracked provider job on a cluster."""

    job_id: int | None = None
    status: str = "UNKNOWN"
    output: str = ""
    exit_code: int = 0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


class ClusterProvider(Protocol):
    """Uniform interface across cloud backends (SkyPilot, Modal, direct GCP/AWS, etc.)."""

    def check(self, project: str | None = None) -> CheckReport: ...

    def up(
        self,
        spec: ClusterSpec,
        *,
        no_setup: bool = False,
    ) -> ClusterInfo: ...

    def down(self, name: str) -> None: ...

    def status(
        self,
        name: str | None = None,
        *,
        refresh: bool = True,
    ) -> list[ClusterInfo]: ...

    def exec(
        self,
        name: str,
        command: str,
        *,
        env: dict[str, str] | None = None,
    ) -> ExecResult: ...

    def launch_job(
        self,
        name: str,
        script: str,
        *,
        workdir: Path | None = None,
        env: dict[str, str] | None = None,
        file_mounts: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> JobResult: ...

    def rsync(
        self,
        name: str,
        src: str,
        dst: str,
        *,
        direction: Literal["up", "down"],
        excludes: Sequence[str] = (),
    ) -> None: ...

    def ssh_target(self, name: str) -> str: ...

    def set_autostop(
        self,
        name: str,
        idle_minutes: int,
        *,
        down: bool = True,
    ) -> None: ...
