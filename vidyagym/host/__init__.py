"""Reaching the machine the games run on: directly, or from the builder sandbox over HTTP.

`host()` decides which, and is the only place that does: inside the sandbox
($VIDYAGYM_HOST_URL is set) it returns a `RemoteHost` that asks `vidyagym host serve`; everywhere
else a `LocalHost` that acts on this machine. Both take a package as an id or a `Manifest`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from vidyagym.launch.game import GameHandle, LaunchError
from vidyagym.package.manifest import Manifest
from vidyagym.schemas import Report

HOST_URL_ENV = "VIDYAGYM_HOST_URL"
HOST_TOKEN_ENV = "VIDYAGYM_HOST_TOKEN"

PackageRef = Manifest | str


class HostError(LaunchError):
    """The host refused or could not do an operation; `status` is its HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Host(Protocol):
    def platform(self) -> dict[str, Any]: ...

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

    def games(self) -> dict[str, Any]: ...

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


def in_sandbox() -> bool:
    return bool(os.environ.get(HOST_URL_ENV))


def host() -> Host:
    """`RemoteHost` inside the builder sandbox, `LocalHost` everywhere else."""

    if in_sandbox():
        from vidyagym.host.remote import RemoteHost

        return RemoteHost()
    from vidyagym.host.local import LocalHost

    return LocalHost()


def _windows_runtime(host_os: str) -> dict[str, Any] | None:
    if host_os != "macos":
        return None
    missing = [check.name for check in host().runtime_check().failed()]
    return {
        "ready": not missing,
        "detail": (
            "CrossOver bottle with Windows Steam"
            if not missing
            else f"missing {', '.join(missing)}; run `vidyagym runtime setup`"
        ),
    }


def readiness() -> dict[str, Any]:
    """`vidyagym doctor`: this VidyaGym, its adapters, launchers, Docker, and Windows runtime."""

    import platform
    import shutil
    import subprocess
    import sys

    from vidyagym import __version__
    from vidyagym.registry import descriptors

    info = host().platform()
    docker_path = shutil.which("docker")
    docker_ok = False
    if docker_path:
        docker_ok = (
            subprocess.run([docker_path, "info"], capture_output=True).returncode == 0
        )
    return {
        "vidyagym": __version__,
        "python": platform.python_version(),
        "host_os": info["os"],
        "host_arch": info["arch"],
        "in_sandbox": in_sandbox(),
        "platform": platform.platform(),
        "adapters": [d.id for d in descriptors()],
        "launchers": info["launchers"],
        "windows_games": _windows_runtime(info["os"]),
        "docker": {
            "available": docker_ok,
            "detail": (
                "running"
                if docker_ok
                else ("not running" if docker_path else "not installed")
            ),
        },
        "ok": sys.version_info >= (3, 11),
    }


from vidyagym.host.local import LocalHost
from vidyagym.host.remote import RemoteGame, RemoteHost
from vidyagym.host.server import HostServer, auto_approve, prompt_approve

__all__ = [
    "HOST_TOKEN_ENV",
    "HOST_URL_ENV",
    "Host",
    "HostError",
    "HostServer",
    "LocalHost",
    "RemoteGame",
    "RemoteHost",
    "auto_approve",
    "host",
    "in_sandbox",
    "prompt_approve",
    "readiness",
]
