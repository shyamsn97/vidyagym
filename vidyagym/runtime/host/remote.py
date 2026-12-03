"""`RemoteHost`: the host seen from the builder sandbox, through `vidyagym host serve`."""

from __future__ import annotations

import json
import importlib
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote

from vidyagym.runtime.host.protocol import HOST_TOKEN_ENV, HOST_URL_ENV, HostError, PackageRef
from vidyagym.runtime.host.models import (
    CaptureReply,
    CaptureRequest,
    InputRequest,
    InstallModRequest,
    InstanceRequest,
    LaunchReply,
    LaunchRequest,
    ReleaseInputRequest,
    RuntimeRequest,
)
from vidyagym.schemas import Report


def _id(package: PackageRef) -> str:
    return package.id if hasattr(package, "id") else package


def _report(reply: dict[str, Any]) -> Report:
    return Report.model_validate({"checks": reply["checks"]})


class RemoteHost:
    def __init__(self, url: str | None = None, token: str | None = None):
        self.url = (url or os.environ.get(HOST_URL_ENV, "")).rstrip("/")
        self.token = token or os.environ.get(HOST_TOKEN_ENV, "")
        if not self.url:
            raise HostError(0, f"{HOST_URL_ENV} is not set")

    def call(
        self, method: str, path: str, body: dict | None = None, timeout: float = 600
    ) -> dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise HostError(exc.code, f"host service {exc.code}: {detail}") from exc
        except OSError as exc:
            raise HostError(0, f"host service unreachable at {self.url}: {exc}") from exc

    def platform(self) -> dict[str, Any]:
        return self.call("GET", "/platform")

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
    ) -> RemoteGame:
        reply = self.start(
            package,
            port=port,
            launcher=launcher,
            via=via,
            args=args,
            window=window,
            fps_cap=fps_cap,
        )
        return RemoteGame(self, reply["instance"])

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
    ) -> dict[str, Any]:
        return self.start_request(
            LaunchRequest(
                package=_id(package),
                port=port,
                launcher=launcher,
                via=via,
                args=list(args),
                window=window,
                fps_cap=fps_cap,
            )
        ).model_dump(mode="json", exclude_none=True)

    def start_request(self, request: LaunchRequest) -> LaunchReply:
        return LaunchReply.model_validate(
            self.call("POST", "/launch", request.model_dump(mode="json"))
        )

    def capture(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        shape: tuple[int, int] | None = None,
        window: str | None = None,
    ):
        return self.capture_request(
            CaptureRequest(package=_id(package), port=port, shape=shape, window=window)
        )

    def capture_request(self, request: CaptureRequest):
        import base64
        import time

        import numpy as np

        from vidyagym.runtime.capture import Frame

        reply = CaptureReply.model_validate(
            self.call("POST", "/capture", request.model_dump(mode="json"), timeout=30)
        )
        received = time.perf_counter()
        pixels = np.frombuffer(base64.b64decode(reply.data), np.uint8)
        return Frame(
            pixels.reshape(reply.shape),
            received - reply.age_ms / 1000,
            reply.window,
        )

    def send_input(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        action: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        focus: bool = False,
    ) -> dict[str, Any]:
        return self.send_input_request(
            InputRequest(
                package=_id(package),
                port=port,
                action=action or {},
                config=config or {},
                focus=focus,
            )
        )

    def send_input_request(self, request: InputRequest) -> dict[str, Any]:
        return self.call("POST", "/input", request.model_dump(mode="json"), timeout=10)

    def release_input(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
    ) -> dict[str, Any]:
        return self.release_input_request(
            ReleaseInputRequest(package=_id(package), port=port)
        )

    def release_input_request(self, request: ReleaseInputRequest) -> dict[str, Any]:
        return self.call("POST", "/input/release", request.model_dump(mode="json"), timeout=10)

    def methods(self, package: PackageRef) -> dict[str, Any]:
        return self.call("GET", f"/methods/{_id(package)}")

    def games(self, query: str | None = None) -> dict[str, Any]:
        path = f"/games?query={quote(query)}" if query else "/games"
        return self.call("GET", path)

    def scan(self, query: str) -> dict[str, Any]:
        return self.call("GET", f"/games/scan?query={quote(query)}")

    def install_mod(
        self, package: PackageRef, game_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """Have the host place the built artifact in its game; keeps a copy of the receipt here."""

        install = importlib.import_module("vidyagym.package.install")
        InstallError, write_receipt = install.InstallError, install.write_receipt

        try:
            reply = self.call(
                "POST",
                "/install-mod",
                InstallModRequest(
                    package=_id(package), game_dir=str(game_dir) if game_dir else None
                ).model_dump(mode="json"),
            )
        except HostError as exc:
            _, _, detail = str(exc).partition(": ")
            try:
                error = json.loads(detail)
            except ValueError:
                raise InstallError("E_LAUNCHER_UNAVAILABLE", str(exc)) from exc
            raise InstallError(
                error.get("code", "E_LAUNCHER_UNAVAILABLE"), error.get("detail", "")
            ) from exc
        reply.pop("ok", None)
        receipt = {**reply, "via_host": True}
        persisted = {
            key: value
            for key, value in receipt.items()
            if key not in {"stopped", "via_host"}
        }
        write_receipt(persisted)
        return receipt

    def runtime_check(self, package: PackageRef | None = None) -> Report:
        query = f"?package={quote(_id(package))}" if package else ""
        return _report(self.call("GET", f"/runtime{query}"))

    def runtime_setup(
        self, package: PackageRef | None = None, log: Callable[[str], None] = print
    ) -> Report:
        package_id = _id(package) if package else None
        result = self.call(
            "POST",
            "/runtime/setup",
            RuntimeRequest(package=package_id).model_dump(mode="json"),
            timeout=1800,
        )
        for line in result.get("log", []):
            log(line)
        return _report(result)

    def detect(self, package: PackageRef, path: str = ".") -> dict[str, Any]:
        return self.call("GET", f"/detect/{_id(package)}?path={quote(path)}")

    def ls(self, package: PackageRef, path: str = ".") -> dict[str, Any]:
        return self.call("GET", f"/ls/{_id(package)}?path={quote(path)}")

    def game_dirs(self, package: PackageRef) -> dict[str, Any]:
        return self.call("GET", f"/game-dirs/{_id(package)}")

    def packages(self) -> dict[str, Any]:
        return self.call("GET", "/packages")

    def instances(self) -> dict[str, Any]:
        return self.call("GET", "/instances")

    def status(self, instance: str) -> dict[str, Any]:
        return self.call("GET", f"/instances/{instance}")

    def logs(self, instance: str, lines: int = 80) -> dict[str, Any]:
        return self.call("GET", f"/instances/{instance}/logs?lines={lines}")

    def stop(self, instance: str) -> dict[str, Any]:
        return self.call(
            "POST", "/stop", InstanceRequest(instance=instance).model_dump(mode="json")
        )


class RemoteGame:
    """A game started on the host by `vidyagym host serve`."""

    def __init__(self, host: RemoteHost, instance: str):
        self.host = host
        self.instance = instance
        self.guard_report: dict[str, Any] | None = None
        self.terminal_state: str | None = None

    def alive(self) -> bool:
        return bool(self.host.status(self.instance)["alive"])

    def log_tail(self, lines: int = 40) -> str:
        try:
            return self.host.logs(self.instance, lines)["log"]
        except HostError as exc:
            return str(exc)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def stop(self) -> dict[str, Any]:
        reply = self.host.stop(self.instance)
        self.guard_report = reply.get("guard")
        self.terminal_state = reply.get("terminal_state")
        return reply
