"""The operations available on the machine that runs games."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from vidyagym.runtime.launch.game import GameHandle, LaunchError
from vidyagym.runtime.host.models import CaptureRequest, LaunchReply, LaunchRequest
from vidyagym.schemas import Report

HOST_URL_ENV = "VIDYAGYM_HOST_URL"
HOST_TOKEN_ENV = "VIDYAGYM_HOST_TOKEN"

PackageRef = Any


class HostError(LaunchError):
    """The host refused or could not do an operation; `status` is its HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Host(Protocol):
    def platform(self) -> dict[str, Any]: ...

    def start_request(self, request: LaunchRequest) -> LaunchReply: ...
    def capture_request(self, request: CaptureRequest) -> Any: ...

    def launch(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        launcher: str | None = None,
        via: str | None = None,
        args: Sequence[str] = (),
        window: str | None = None,
        fps_cap: float | None = None,
    ) -> GameHandle: ...

    def start(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        launcher: str | None = None,
        via: str | None = None,
        args: Sequence[str] = (),
        window: str | None = None,
        fps_cap: float | None = None,
    ) -> dict[str, Any]: ...

    def capture(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        shape: tuple[int, int] | None = None,
        window: str | None = None,
    ) -> Any: ...

    def methods(self, package: PackageRef) -> dict[str, Any]: ...
    def games(self, query: str | None = None) -> dict[str, Any]: ...
    def scan(self, query: str) -> dict[str, Any]: ...
    def packages(self) -> dict[str, Any]: ...
    def instances(self) -> dict[str, Any]: ...
    def status(self, instance: str) -> dict[str, Any]: ...
    def logs(self, instance: str, lines: int = 80) -> dict[str, Any]: ...
    def stop(self, instance: str) -> dict[str, Any]: ...

    def install_mod(
        self, package: PackageRef, game_dir: str | Path | None = None
    ) -> dict[str, Any]: ...

    def runtime_check(self, package: PackageRef | None = None) -> Report: ...

    def runtime_setup(
        self, package: PackageRef | None = None, log: Callable[[str], None] = print
    ) -> Report: ...

    def detect(self, package: PackageRef, path: str = ".") -> dict[str, Any]: ...
    def ls(self, package: PackageRef, path: str = ".") -> dict[str, Any]: ...
    def game_dirs(self, package: PackageRef) -> dict[str, Any]: ...

