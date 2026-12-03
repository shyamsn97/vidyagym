"""Typed JSON contracts shared by local, remote, and HTTP host implementations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HostModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class EmptyRequest(HostModel):
    pass


class PackageRequest(HostModel):
    package: str


class LaunchRequest(PackageRequest):
    port: int | None = None
    launcher: str | None = None
    via: str | None = None
    args: list[str] = Field(default_factory=list)
    window: str | None = None
    fps_cap: float | None = None


class LaunchReply(HostModel):
    instance: str
    pid: int
    port: int
    method: str | None = None
    command: list[str] | None = None
    log: str | None = None
    run_id: str | None = None
    lifecycle_state: str | None = None
    terminal_state: str | None = None


class CaptureRequest(PackageRequest):
    port: int | None = None
    shape: tuple[int, int] | None = None
    window: str | None = None


class CaptureReply(HostModel):
    shape: tuple[int, ...]
    data: str
    age_ms: float
    window: dict[str, Any]


class InputRequest(PackageRequest):
    port: int | None = None
    action: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    focus: bool = False


class ReleaseInputRequest(PackageRequest):
    port: int | None = None


class InstanceRequest(HostModel):
    instance: str


class LogsRequest(InstanceRequest):
    lines: int = 80


class InstanceReply(HostModel):
    instance: str
    alive: bool
    package: str | None = None
    pid: int | None = None
    returncode: int | None = None
    log: str | None = None
    guard: dict[str, Any] | None = None
    run_id: str | None = None
    lifecycle_state: str | None = None
    terminal_state: str | None = None
    process_state: str | None = None


class LogsReply(HostModel):
    instance: str
    log: str


class InstallModRequest(PackageRequest):
    game_dir: str | None = None


class RuntimeRequest(HostModel):
    package: str | None = None


class PathRequest(PackageRequest):
    path: str = "."


class ScanRequest(HostModel):
    query: str


__all__ = [
    "CaptureReply",
    "CaptureRequest",
    "EmptyRequest",
    "HostModel",
    "InputRequest",
    "InstallModRequest",
    "InstanceReply",
    "InstanceRequest",
    "LaunchReply",
    "LaunchRequest",
    "LogsReply",
    "LogsRequest",
    "PackageRequest",
    "PathRequest",
    "ReleaseInputRequest",
    "RuntimeRequest",
    "ScanRequest",
]
