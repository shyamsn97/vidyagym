"""`vidyagym host serve`: the only way the builder sandbox can touch games on the host.

It exposes a few operations, and only for packages declared by a `vidyagym.yaml`
inside the mounted workspace: list packages, launch, stop, read logs, list files in
the game directory, detect the game's platform, and install the built bridge artifact.
`/platform` reports the host OS and launchers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from vidyagym.launch.detect import detect_game, host_info
from vidyagym.launch.process import LaunchError, LocalGame, expand_command, start_local
from vidyagym.package.install import InstallError, install
from vidyagym.package.manifest import (
    MANIFEST_NAME,
    Manifest,
    ManifestError,
    load_manifest,
)

SKIP_DIRS = {".git", ".gradle", "build", "run", "node_modules", ".venv", "__pycache__"}
Approver = Callable[[str, list[str]], bool]


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def auto_approve(adapter_id: str, command: list[str]) -> bool:
    return True


def prompt_approve(adapter_id: str, command: list[str]) -> bool:
    answer = input(
        f"[vidyagym host] launch {adapter_id}: {' '.join(command)}  allow? [y/N] "
    )
    return answer.strip().lower() in {"y", "yes"}


class HostService:
    def __init__(
        self,
        workspace: str | Path,
        *,
        approve: Approver = prompt_approve,
        log: Callable[[str], None] = print,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        self.approve = approve
        self.log = log
        self.instances: dict[str, tuple[str, LocalGame]] = {}
        self._approved: set[str] = set()
        self._lock = threading.Lock()

    def packages(self) -> dict[str, Manifest]:
        found: dict[str, Manifest] = {}
        for path in self._manifest_paths(self.workspace, depth=4):
            try:
                manifest = load_manifest(path)
            except ManifestError:
                continue
            found.setdefault(manifest.id, manifest)
        return found

    def _manifest_paths(self, root: Path, depth: int):
        if (root / MANIFEST_NAME).is_file():
            yield root / MANIFEST_NAME
        if depth == 0:
            return
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and child.name not in SKIP_DIRS
                and not child.is_symlink()
            ):
                yield from self._manifest_paths(child, depth - 1)

    def package(self, adapter_id: str) -> Manifest:
        try:
            return self.packages()[adapter_id]
        except KeyError:
            raise ServiceError(
                404, f"no vidyagym.yaml with id {adapter_id!r} in {self.workspace}"
            ) from None

    def launch(
        self, adapter_id: str, port: int | None, launcher: str | None
    ) -> dict[str, Any]:
        manifest = self.package(adapter_id)
        port = port or manifest.port
        if not manifest.launch:
            raise ServiceError(
                400, f"{adapter_id}: vidyagym.yaml has no launch command"
            )
        from vidyagym.launch.process import resolve_game_dir

        game_dir = resolve_game_dir(manifest)
        try:
            command = expand_command(manifest.launch, game_dir=game_dir, port=port)
        except LaunchError as exc:
            raise ServiceError(400, str(exc)) from exc
        key = hashlib.sha256(
            json.dumps([adapter_id, str(manifest.root), command]).encode()
        ).hexdigest()
        if key not in self._approved:
            if not self.approve(adapter_id, command):
                raise ServiceError(403, "launch was not approved on the host")
            self._approved.add(key)
        with self._lock:
            for instance, (owner, game) in list(self.instances.items()):
                if owner == adapter_id and game.alive():
                    self.log(
                        f"[vidyagym host] stopping previous {adapter_id} instance {instance}"
                    )
                    game.stop()
            try:
                game = start_local(
                    manifest, port=port, game_dir=game_dir, launcher=launcher
                )
            except LaunchError as exc:
                raise ServiceError(400, str(exc)) from exc
            instance = secrets.token_hex(4)
            self.instances[instance] = (adapter_id, game)
        self.log(
            f"[vidyagym host] launched {adapter_id} as {instance} (pid {game.pid}): {command}"
        )
        return {
            "instance": instance,
            "pid": game.pid,
            "port": port,
            "log": str(game.log_path),
        }

    def _instance(self, instance: str) -> LocalGame:
        try:
            return self.instances[instance][1]
        except KeyError:
            raise ServiceError(404, f"unknown instance {instance!r}") from None

    def stop(self, instance: str) -> dict[str, Any]:
        game = self._instance(instance)
        game.stop()
        self.log(f"[vidyagym host] stopped {instance}")
        return {"instance": instance, "alive": game.alive()}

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

    def install_mod(self, adapter_id: str, game_dir: str | None) -> dict[str, Any]:
        manifest = self.package(adapter_id)
        try:
            receipt = install(
                manifest.root, game_dir=game_dir, pip=False, build=False, via_host=False
            )
        except InstallError as exc:
            raise ServiceError(400, json.dumps(exc.to_json())) from exc
        self.log(f"[vidyagym host] installed {adapter_id}: {receipt['files']}")
        return receipt

    def game_dirs(self, adapter_id: str) -> dict[str, Any]:
        manifest = self.package(adapter_id)
        return {
            "id": adapter_id,
            "candidates": [
                {"path": str(p), "exists": p.is_dir()}
                for p in manifest.game_dir_candidates()
            ],
        }

    def _game_path(self, adapter_id: str, relative: str) -> Path:
        manifest = self.package(adapter_id)
        base = manifest.find_game_dir()
        if base is None:
            raise ServiceError(
                404, f"{adapter_id}: none of the game_dir candidates exist"
            )
        base = base.resolve()
        target = (base / relative).resolve()
        if target != base and base not in target.parents:
            raise ServiceError(400, "path escapes the game directory")
        if not target.exists():
            raise ServiceError(404, f"{target} does not exist")
        return target

    def detect(self, adapter_id: str, relative: str) -> dict[str, Any]:
        return detect_game(self._game_path(adapter_id, relative))

    def ls(self, adapter_id: str, relative: str) -> dict[str, Any]:
        target = self._game_path(adapter_id, relative)
        if target.is_file():
            return {"path": str(target), "size": target.stat().st_size}
        entries = []
        for child in sorted(target.iterdir())[:500]:
            entries.append(
                {
                    "name": child.name + ("/" if child.is_dir() else ""),
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
        return {"path": str(target), "entries": entries}

    def shutdown(self) -> None:
        for _, game in self.instances.values():
            game.stop()


def _handler(service: HostService, token: str) -> type[BaseHTTPRequestHandler]:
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

        def _authorized(self) -> bool:
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            return hmac.compare_digest(supplied.encode(), token.encode())

        def _dispatch(self, method: str) -> None:
            if not self._authorized():
                self._reply(401, {"error": "missing or wrong token"})
                return
            url = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            body: dict[str, Any] = {}
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            parts = [p for p in url.path.split("/") if p]
            try:
                self._reply(200, self._route(method, parts, query, body))
            except ServiceError as exc:
                self._reply(exc.status, {"error": str(exc)})
            except Exception as exc:
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _route(
            self,
            method: str,
            parts: list[str],
            query: dict[str, str],
            body: dict[str, Any],
        ) -> dict[str, Any]:
            if method == "GET" and parts == ["packages"]:
                return {
                    "workspace": str(service.workspace),
                    "packages": {
                        pid: str(m.root.relative_to(service.workspace))
                        for pid, m in service.packages().items()
                    },
                }
            if method == "GET" and parts == ["instances"]:
                return {"instances": [service.status(i) for i in service.instances]}
            if method == "GET" and len(parts) == 2 and parts[0] == "instances":
                return service.status(parts[1])
            if (
                method == "GET"
                and len(parts) == 3
                and parts[0] == "instances"
                and parts[2] == "logs"
            ):
                return service.logs(parts[1], int(query.get("lines", 80)))
            if method == "GET" and len(parts) == 2 and parts[0] == "game-dirs":
                return service.game_dirs(parts[1])
            if method == "GET" and len(parts) == 2 and parts[0] == "ls":
                return service.ls(parts[1], query.get("path", "."))
            if method == "GET" and parts == ["platform"]:
                return host_info()
            if method == "GET" and len(parts) == 2 and parts[0] == "detect":
                return service.detect(parts[1], query.get("path", "."))
            if method == "POST" and parts == ["launch"]:
                return service.launch(
                    body["package"], body.get("port"), body.get("launcher")
                )
            if method == "POST" and parts == ["stop"]:
                return service.stop(body["instance"])
            if method == "POST" and parts == ["install-mod"]:
                return service.install_mod(body["package"], body.get("game_dir"))
            raise ServiceError(404, f"no route {method} /{'/'.join(parts)}")

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return Handler


class HostServer:
    def __init__(
        self,
        service: HostService,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
    ):
        self.service = service
        self.token = token or secrets.token_urlsafe(24)
        self.httpd = ThreadingHTTPServer((host, port), _handler(service, self.token))
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "HostServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.service.shutdown()
