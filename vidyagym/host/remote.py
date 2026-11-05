"""`RemoteHost`: the host seen from the builder sandbox, through `vidyagym host serve`."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from vidyagym.host import HOST_TOKEN_ENV, HOST_URL_ENV, HostError, PackageRef
from vidyagym.package.manifest import Manifest
from vidyagym.schemas import Report


def _id(package: PackageRef) -> str:
    return package.id if isinstance(package, Manifest) else package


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
        body = {
            "package": _id(package),
            "port": port,
            "launcher": launcher,
            "via": via,
            "args": list(args),
            "window": window,
            "fps_cap": fps_cap,
        }
        return self.call("POST", "/launch", body)

    def capture(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        shape: tuple[int, int] | None = None,
        window: str | None = None,
    ):
        import base64
        import time

        import numpy as np

        from vidyagym.capture import Frame

        body = {
            "package": _id(package),
            "port": port,
            "shape": list(shape) if shape else None,
            "window": window,
        }
        reply = self.call("POST", "/capture", body, timeout=30)
        received = time.perf_counter()
        pixels = np.frombuffer(base64.b64decode(reply["data"]), np.uint8)
        return Frame(
            pixels.reshape(reply["shape"]),
            received - reply["age_ms"] / 1000,
            reply["window"],
        )

    def methods(self, package: PackageRef) -> dict[str, Any]:
        return self.call("GET", f"/methods/{_id(package)}")

    def games(self) -> dict[str, Any]:
        return self.call("GET", "/games")

    def scan(self, query: str) -> dict[str, Any]:
        return self.call("GET", f"/games/scan?query={quote(query)}")

    def install_mod(
        self, package: PackageRef, game_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """Have the host place the built artifact in its game; keeps a copy of the receipt here."""

        from vidyagym.package.install import InstallError, receipt_path

        try:
            reply = self.call(
                "POST",
                "/install-mod",
                {"package": _id(package), "game_dir": str(game_dir) if game_dir else None},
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
        receipt_path(receipt["id"]).write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        return receipt

    def runtime_check(self, package: PackageRef | None = None) -> Report:
        query = f"?package={quote(_id(package))}" if package else ""
        return _report(self.call("GET", f"/runtime{query}"))

    def runtime_setup(
        self, package: PackageRef | None = None, log: Callable[[str], None] = print
    ) -> Report:
        package_id = _id(package) if package else None
        result = self.call("POST", "/runtime/setup", {"package": package_id}, timeout=1800)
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
        return self.call("POST", "/stop", {"instance": instance})


class RemoteGame:
    """A game started on the host by `vidyagym host serve`."""

    def __init__(self, host: RemoteHost, instance: str):
        self.host = host
        self.instance = instance
        self.guard_report: dict[str, Any] | None = None

    def alive(self) -> bool:
        try:
            return bool(self.host.status(self.instance)["alive"])
        except HostError:
            return False

    def log_tail(self, lines: int = 40) -> str:
        try:
            return self.host.logs(self.instance, lines)["log"]
        except HostError as exc:
            return str(exc)

    def stop(self) -> None:
        try:
            reply = self.host.stop(self.instance)
        except HostError:
            return
        self.guard_report = reply.get("guard")
