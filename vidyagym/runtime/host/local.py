"""`LocalHost`: each host operation, done on this machine."""

from __future__ import annotations

import json
import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from vidyagym.runtime.host.protocol import HostError, PackageRef
from vidyagym.runtime.host.models import CaptureRequest, LaunchReply, LaunchRequest
from vidyagym.runtime.launch.detect import detect_game, host_info
from vidyagym.runtime.launch.game import (
    Game,
    LocalGame,
    _read_pidfile,
    _running,
    state_file,
    stop_leftovers,
    stop_local,
    tail,
)
from vidyagym.runtime.launch.run import RunTransaction, TERMINAL_STATES
from vidyagym.paths import games_dir
from vidyagym.schemas import Report, parse_resolution


class LocalHost:
    """Packages are found by id under `workspace` (default: the current directory), else
    among installed packages.

    `start` leaves the game running for later commands, as instance `<id>-<port>`; `status`,
    `logs` and `stop` find it again from the state files in `~/.vidyagym/games`."""

    def __init__(
        self,
        workspace: str | Path | None = None,
        catalog: Any | None = None,
    ):
        self.workspace = Path(workspace).expanduser().resolve() if workspace else None
        self.catalog = catalog or (
            importlib.import_module("vidyagym.package.catalog").WorkspaceCatalog(self.workspace)
            if self.workspace is not None
            else None
        )

    def package(self, package: PackageRef) -> Any:
        Manifest = importlib.import_module("vidyagym.package.manifest").Manifest
        package_module = importlib.import_module("vidyagym.package.package")
        if isinstance(package, Manifest):
            return package
        try:
            if self.catalog is not None:
                return self.catalog.manifest(package)
            return package_module.Package.find(package, self.workspace).manifest
        except package_module.PackageNotFound as exc:
            raise HostError(404, str(exc)) from None

    def platform(self) -> dict[str, Any]:
        return host_info()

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
    ) -> LocalGame:
        manifest = self.package(package)
        game = Game(
            manifest.launch_spec(),
            launcher=launcher,
            via=via,
            window=window,
            fps_cap=fps_cap,
        )
        return game.launch(port, args)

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
        """Launch and leave the game running (stopping this package's previous one)."""

        manifest = self.package(package)
        port = manifest.port if port is None else port
        game = Game(
            manifest.launch_spec(),
            launcher=launcher,
            via=via,
            window=window,
            fps_cap=fps_cap,
        )
        stop_leftovers(manifest.id, game_dir=game.game_dir)
        started = game.launch(port, args)
        return {
            "instance": f"{manifest.id}-{port}",
            "pid": started.pid,
            "port": port,
            **_state(manifest.id, port),
        }

    def start_request(self, request: LaunchRequest) -> LaunchReply:
        return LaunchReply.model_validate(
            self.start(
                request.package,
                port=request.port,
                launcher=request.launcher,
                via=request.via,
                args=request.args,
                window=request.window,
                fps_cap=request.fps_cap,
            )
        )

    def capture(
        self,
        package: PackageRef,
        *,
        port: int | None = None,
        shape: tuple[int, int] | None = None,
        window: str | None = None,
    ):
        """The game's window now (`vidyagym.capture.Frame`), scaled to `shape` =
        `(height, width)`. `window` (WIDTHxHEIGHT, default the manifest's) is the client
        area's aspect, used to drop the title bar."""

        from vidyagym.runtime.capture import CaptureError, WindowCapture

        manifest = self.package(package)
        port = port or manifest.port
        key = (manifest.id, port)
        capture = _CAPTURES.get(key)
        if capture is None:
            width, height = parse_resolution(window or manifest.window)
            capture = _CAPTURES[key] = WindowCapture(
                lambda: _game_pids(manifest, port), aspect=width / height
            )
        try:
            return capture.grab(shape)
        except CaptureError as exc:
            raise HostError(503, str(exc)) from None

    def capture_request(self, request: CaptureRequest):
        return self.capture(
            request.package,
            port=request.port,
            shape=request.shape,
            window=request.window,
        )

    def methods(self, package: PackageRef) -> dict[str, Any]:
        from vidyagym.runtime.launch.methods import methods_json

        return methods_json(self.package(package).launch_spec())

    def games(self, query: str | None = None) -> dict[str, Any]:
        discovery = importlib.import_module("vidyagym.builder.discovery")
        items = discovery.search_games(query) if query else discovery.list_games()
        return {"games": items}

    def scan(self, query: str) -> dict[str, Any]:
        discovery = importlib.import_module("vidyagym.builder.discovery")
        try:
            return discovery.scan_game(query)
        except discovery.GameNotFound as exc:
            raise HostError(404, str(exc)) from None

    def packages(self) -> dict[str, Any]:
        workspace = self.workspace or Path.cwd()
        Package = importlib.import_module("vidyagym.package.package").Package
        return {
            "workspace": str(workspace),
            "packages": {
                pid: str(p.manifest.root) for pid, p in Package.discover(workspace).items()
            },
        }

    def instances(self) -> dict[str, Any]:
        names = sorted(p.name.removesuffix(".pid") for p in games_dir().glob("*.pid"))
        return {"instances": [self.status(n) for n in names]}

    def status(self, instance: str) -> dict[str, Any]:
        adapter_id, port = _split(instance)
        found = _read_pidfile(state_file(adapter_id, port, "pid"))
        info = _state(adapter_id, port)
        if found is None and not info:
            raise HostError(404, f"unknown instance {instance!r}")
        return {
            "instance": instance,
            "package": adapter_id,
            "alive": found is not None and _running(found[0]),
            "pid": found[0] if found else None,
            **info,
        }

    def logs(self, instance: str, lines: int = 80) -> dict[str, Any]:
        log = self.status(instance).get("log")
        return {"instance": instance, "log": tail(Path(log), lines) if log else ""}

    def stop(self, instance: str) -> dict[str, Any]:
        adapter_id, port = _split(instance)
        result = stop_local(adapter_id, port)
        return {"instance": instance, **result}

    def install_mod(
        self, package: PackageRef, game_dir: str | Path | None = None
    ) -> dict[str, Any]:
        place = importlib.import_module("vidyagym.package.install").place
        return place(self.package(package), game_dir)

    def runtime_check(self, package: PackageRef | None = None) -> Report:
        from vidyagym.runtime.launch.runtime import check

        return check(self.package(package).launch_spec() if package else None)

    def runtime_setup(
        self, package: PackageRef | None = None, log: Callable[[str], None] = print
    ) -> Report:
        from vidyagym.runtime.launch.runtime import setup

        return setup(self.package(package).launch_spec() if package else None, log=log)

    def game_dirs(self, package: PackageRef) -> dict[str, Any]:
        manifest = self.package(package)
        return {
            "id": manifest.id,
            "candidates": [
                {"path": str(p), "exists": p.is_dir()} for p in manifest.game_dir_candidates()
            ],
        }

    def game_path(self, package: PackageRef, relative: str = ".") -> Path:
        """A path inside the package's game directory; never outside it."""

        manifest = self.package(package)
        base = Game(manifest).game_dir
        if base is None or not base.is_dir():
            raise HostError(404, f"{manifest.id}: none of the game_dir candidates exist")
        base = base.resolve()
        target = (base / relative).resolve()
        if target != base and base not in target.parents:
            raise HostError(400, "path escapes the game directory")
        if not target.exists():
            raise HostError(404, f"{target} does not exist")
        return target

    def detect(self, package: PackageRef, path: str = ".") -> dict[str, Any]:
        return detect_game(self.game_path(package, path))

    def ls(self, package: PackageRef, path: str = ".") -> dict[str, Any]:
        target = self.game_path(package, path)
        if target.is_file():
            return {"path": str(target), "size": target.stat().st_size}
        return {
            "path": str(target),
            "entries": [
                {
                    "name": child.name + ("/" if child.is_dir() else ""),
                    "size": child.stat().st_size if child.is_file() else None,
                }
                for child in sorted(target.iterdir())[:500]
            ],
        }


_CAPTURES: dict[tuple[str, int], Any] = {}
"""One `WindowCapture` per instance, so the window is looked up once, not every frame."""


def _game_pids(manifest: Any, port: int) -> list[int]:
    """The launched game (from its pidfile) plus anything running from the game directory."""

    from vidyagym.runtime.launch.methods import game_processes

    pids = []
    found = _read_pidfile(state_file(manifest.id, port, "pid"))
    if found is not None and _running(found[0]):
        pids.append(found[0])
    game_dir = Game(manifest).game_dir
    if game_dir is not None and game_dir.is_dir():
        pids.extend(game_processes(game_dir))
    return pids


def _split(instance: str) -> tuple[str, int]:
    adapter_id, _, port = instance.rpartition("-")
    if not adapter_id or not port.isdigit():
        raise HostError(400, f"instance {instance!r} is not <id>-<port>")
    return adapter_id, int(port)


def _state(adapter_id: str, port: int) -> dict[str, Any]:
    """Persisted launch and terminal state for one instance."""

    run = RunTransaction.load(state_file(adapter_id, port, "run.json"))
    if run is not None:
        lifecycle = run.state.get("state")
        return {
            "run_id": run.state.get("run_id"),
            "lifecycle_state": lifecycle,
            "terminal_state": lifecycle if lifecycle in TERMINAL_STATES else None,
            "method": run.state.get("method"),
            "command": run.state.get("command"),
            "log": run.state.get("log"),
            "process_state": run.state.get("process_state"),
        }
    try:
        return json.loads(state_file(adapter_id, port, "json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
