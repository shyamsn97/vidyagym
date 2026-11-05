"""`vidyagym host serve`: the only way the builder sandbox can touch games on the host.

It serves a `LocalHost` over HTTP, only for packages declared by a `vidyagym.yaml` inside the
mounted workspace: list packages, list their launch methods, launch, stop, read logs, list files
in the game directory, detect the game's platform, install the built bridge artifact, and check
or set up the runtime (CrossOver bottle with Steam). `/platform` reports the host OS and
launchers; `/games` and `/games/scan` list and scan installed games (read-only). Launches and
runtime setup need approval on the host.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from vidyagym.checks import report_json
from vidyagym.host import HostError
from vidyagym.host.local import LocalHost
from vidyagym.launch.game import Game, LaunchError, LocalGame
from vidyagym.launch.guard import summary
from vidyagym.launch.launchers import UnsupportedPlatform
from vidyagym.package.install import InstallError
from vidyagym.package.manifest import Manifest
from vidyagym.package.package import Package

Approver = Callable[[str, list[str]], bool]


def auto_approve(adapter_id: str, command: list[str]) -> bool:
    return True


def prompt_approve(adapter_id: str, command: list[str]) -> bool:
    answer = input(
        f"[vidyagym host] launch {adapter_id}: {' '.join(command)}  allow? [y/N] "
    )
    return answer.strip().lower() in {"y", "yes"}


@dataclass
class Request:
    args: list[str]
    query: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] = field(default_factory=dict)


Route = Callable[[Request], dict[str, Any]]


class HostServer:
    """Serves a `LocalHost` for one workspace's packages; tracks the games it launched."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        approve: Approver = prompt_approve,
        log: Callable[[str], None] = print,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        self.local = LocalHost(self.workspace)
        self.approve = approve
        self.log = log
        self.instances: dict[str, tuple[str, LocalGame]] = {}
        self._approved: set[str] = set()
        self._lock = threading.Lock()
        self.routes: dict[tuple[str, str], Route] = {
            ("GET", "packages"): lambda r: self.packages_json(),
            ("GET", "platform"): lambda r: self.local.platform(),
            ("GET", "instances"): lambda r: {
                "instances": [self.status(i) for i in list(self.instances)]
            },
            ("GET", "instances/*"): lambda r: self.status(r.args[0]),
            ("GET", "instances/*/logs"): lambda r: self.logs(
                r.args[0], int(r.query.get("lines", 80))
            ),
            ("GET", "game-dirs/*"): lambda r: self.local.game_dirs(self.package(r.args[0])),
            ("GET", "ls/*"): lambda r: self.local.ls(
                self.package(r.args[0]), r.query.get("path", ".")
            ),
            ("GET", "detect/*"): lambda r: self.local.detect(
                self.package(r.args[0]), r.query.get("path", ".")
            ),
            ("GET", "runtime"): lambda r: self.runtime_check(r.query.get("package")),
            ("POST", "runtime/setup"): lambda r: self.runtime_setup(r.body.get("package")),
            ("GET", "methods/*"): lambda r: self.local.methods(self.package(r.args[0])),
            ("GET", "games"): lambda r: self.local.games(),
            ("GET", "games/scan"): lambda r: self.scan(r.query.get("query", "")),
            ("POST", "launch"): lambda r: self.launch(
                r.body["package"],
                r.body.get("port"),
                r.body.get("launcher"),
                r.body.get("via"),
                r.body.get("args") or [],
                r.body.get("window"),
                r.body.get("fps_cap"),
            ),
            ("POST", "capture"): lambda r: self.capture(
                r.body["package"], r.body.get("port"), r.body.get("shape"), r.body.get("window")
            ),
            ("POST", "stop"): lambda r: self.stop_instance(r.body["instance"]),
            ("POST", "install-mod"): lambda r: self.install_mod(
                r.body["package"], r.body.get("game_dir")
            ),
        }
        self.token = token or secrets.token_urlsafe(24)
        self.httpd = ThreadingHTTPServer((host, port), _handler(self))
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ operations

    def packages(self) -> dict[str, Manifest]:
        return {pid: p.manifest for pid, p in Package.discover(self.workspace).items()}

    def packages_json(self) -> dict[str, Any]:
        return {
            "workspace": str(self.workspace),
            "packages": {
                pid: str(m.root.relative_to(self.workspace))
                for pid, m in self.packages().items()
            },
        }

    def package(self, adapter_id: str) -> Manifest:
        """Only packages declared inside the workspace, never installed ones elsewhere."""

        try:
            return self.packages()[adapter_id]
        except KeyError:
            raise HostError(
                404, f"no vidyagym.yaml with id {adapter_id!r} in {self.workspace}"
            ) from None

    def launch(
        self,
        adapter_id: str,
        port: int | None,
        launcher: str | None,
        via: str | None = None,
        args: list[str] | None = None,
        window: str | None = None,
        fps_cap: float | None = None,
    ) -> dict[str, Any]:
        manifest = self.package(adapter_id)
        port = port or manifest.port
        args = [str(a) for a in args or []]
        game = Game(manifest, launcher=launcher, via=via, window=window, fps_cap=fps_cap)
        choice = game.method()
        command = game.command(port, args, choice)
        key = hashlib.sha256(
            json.dumps([adapter_id, str(manifest.root), choice.name, command]).encode()
        ).hexdigest()
        self._require_approval(key, f"{adapter_id} via {choice.name}", command, "launch")
        with self._lock:
            self._stop_package(adapter_id, "previous")
            started = game.launch(port, args)
            instance = secrets.token_hex(4)
            self.instances[instance] = (adapter_id, started)
        self.log(
            f"[vidyagym host] launched {adapter_id} as {instance} via {choice.name} "
            f"(pid {started.pid}): {command}"
        )
        return {
            "instance": instance,
            "pid": started.pid,
            "port": port,
            "method": choice.name,
            "command": command,
            "log": str(started.log_path),
        }

    def scan(self, query: str) -> dict[str, Any]:
        """Only installed games (Steam, Epic, Xbox) and declared packages' game directories,
        never an arbitrary host path."""

        from vidyagym.games import GameNotFound, resolve

        try:
            game = resolve(query)
        except GameNotFound as exc:
            raise HostError(404, str(exc)) from None
        if game.get("store") is None:
            declared = {
                str(d.resolve())
                for m in self.packages().values()
                for d in m.game_dir_candidates()
                if d.is_dir()
            }
            if str(Path(game["path"]).resolve()) not in declared:
                raise HostError(
                    403, f"{query!r} is neither an installed game nor a declared game_dir"
                )
        return self.local.scan(game["path"])

    def capture(
        self,
        adapter_id: str,
        port: int | None,
        shape: list[int] | None,
        window: str | None,
    ) -> dict[str, Any]:
        """The package's game window as base64 RGB bytes, with its age when sent."""

        import base64
        import time

        frame = self.local.capture(
            self.package(adapter_id),
            port=port,
            shape=tuple(shape) if shape else None,
            window=window,
        )
        return {
            "shape": list(frame.pixels.shape),
            "data": base64.b64encode(frame.pixels.tobytes()).decode(),
            "age_ms": (time.perf_counter() - frame.t) * 1000,
            "window": frame.window,
        }

    def _instance(self, instance: str) -> LocalGame:
        try:
            return self.instances[instance][1]
        except KeyError:
            raise HostError(404, f"unknown instance {instance!r}") from None

    def stop_instance(self, instance: str) -> dict[str, Any]:
        game = self._instance(instance)
        game.stop()
        self.log(f"[vidyagym host] stopped {instance}; {summary(game.guard_report)}")
        return {"instance": instance, "alive": game.alive(), "guard": game.guard_report}

    def status(self, instance: str) -> dict[str, Any]:
        game = self._instance(instance)
        return {
            "instance": instance,
            "package": self.instances[instance][0],
            "alive": game.alive(),
            "pid": game.pid,
            "returncode": game.process.poll(),
            "log": str(game.log_path),
        }

    def logs(self, instance: str, lines: int) -> dict[str, Any]:
        return {"instance": instance, "log": self._instance(instance).log_tail(lines)}

    def _stop_package(self, adapter_id: str, why: str) -> None:
        for instance, (owner, game) in list(self.instances.items()):
            if owner != adapter_id or not (game.alive() or game.guard):
                continue
            if game.alive():
                self.log(f"[vidyagym host] stopping {why} {adapter_id} instance {instance}")
            game.stop()
            self.log(f"[vidyagym host] {instance}: {summary(game.guard_report)}")

    def install_mod(self, adapter_id: str, game_dir: str | None) -> dict[str, Any]:
        manifest = self.package(adapter_id)
        with self._lock:
            self._stop_package(adapter_id, "outdated")
        receipt = self.local.install_mod(manifest, game_dir)
        self.log(f"[vidyagym host] installed {adapter_id}: {receipt['files']}")
        return receipt

    def runtime_check(self, adapter_id: str | None) -> dict[str, Any]:
        manifest = self.package(adapter_id) if adapter_id else None
        return report_json(self.local.runtime_check(manifest))

    def runtime_setup(self, adapter_id: str | None) -> dict[str, Any]:
        manifest = self.package(adapter_id) if adapter_id else None
        plan = [
            "create a CrossOver bottle if missing",
            "install Windows Steam into it",
            "link your Steam libraries",
            "open Steam for you to log in",
        ]
        self._require_approval(
            "runtime", f"runtime setup ({adapter_id or 'windows'})", plan, "runtime setup"
        )
        lines: list[str] = []

        def log(line: str) -> None:
            lines.append(line)
            self.log(f"[vidyagym host] {line}")

        return {**report_json(self.local.runtime_setup(manifest, log=log)), "log": lines}

    def _require_approval(self, key: str, what: str, details: list[str], action: str) -> None:
        if key in self._approved:
            return
        if not self.approve(what, details):
            raise HostError(403, f"{action} was not approved on the host")
        self._approved.add(key)

    def shutdown(self) -> None:
        for _, game in self.instances.values():
            game.stop()

    # ------------------------------------------------------------------ HTTP

    def handle(
        self, method: str, path: str, query: dict[str, str], body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Route one request; returns (HTTP status, JSON body)."""

        parts = [p for p in path.split("/") if p]
        for (route_method, pattern), route in self.routes.items():
            segments = pattern.split("/")
            if route_method != method or len(segments) != len(parts):
                continue
            if all(s == "*" or s == p for s, p in zip(segments, parts)):
                args = [p for s, p in zip(segments, parts) if s == "*"]
                return self._call(route, Request(args, query, body))
        return 404, {"error": f"no route {method} /{'/'.join(parts)}"}

    def _call(self, route: Route, request: Request) -> tuple[int, dict[str, Any]]:
        try:
            return 200, route(request)
        except HostError as exc:
            return exc.status, {"error": str(exc)}
        except InstallError as exc:
            return 400, {"error": json.dumps(exc.to_json())}
        except (LaunchError, UnsupportedPlatform) as exc:
            return 400, {"error": str(exc)}
        except Exception as exc:
            return 500, {"error": f"{type(exc).__name__}: {exc}"}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> HostServer:
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.shutdown()


def _handler(server: HostServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _reply(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _dispatch(self, method: str) -> None:
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(supplied.encode(), server.token.encode()):
                self._reply(401, {"error": "missing or wrong token"})
                return
            url = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            body: dict[str, Any] = {}
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            self._reply(*server.handle(method, url.path, query, body))

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return Handler
