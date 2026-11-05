"""`LocalHost`: each host operation, done on this machine."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from vidyagym.host import HostError, PackageRef
from vidyagym.launch.detect import detect_game, host_info
from vidyagym.launch.game import (
    Game,
    LocalGame,
    _read_pidfile,
    _running,
    state_file,
    stop_leftovers,
    stop_local,
    tail,
)
from vidyagym.package.manifest import Manifest
from vidyagym.package.package import Package, PackageNotFound
from vidyagym.paths import games_dir
from vidyagym.schemas import Report


class LocalHost:
    """Packages are found by id under `workspace` (default: the current directory), else
    among installed packages.

    `start` leaves the game running for later commands, as instance `<id>-<port>`; `status`,
    `logs` and `stop` find it again from the state files in `~/.vidyagym/games`."""

    def __init__(self, workspace: str | Path | None = None):
        self.workspace = Path(workspace).expanduser().resolve() if workspace else None

    def package(self, package: PackageRef) -> Manifest:
        if isinstance(package, Manifest):
            return package
        try:
            return Package.find(package, self.workspace).manifest
        except PackageNotFound as exc:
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
        game = Game(
            self.package(package), launcher=launcher, via=via, window=window, fps_cap=fps_cap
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
        port = port or manifest.port
        stop_leftovers(manifest.id)
        started = self.launch(
            manifest,
            port=port,
            launcher=launcher,
            via=via,
            args=args,
            window=window,
            fps_cap=fps_cap,
        )
        return {
            "instance": f"{manifest.id}-{port}",
            "pid": started.pid,
            "port": port,
            **_state(manifest.id, port),
        }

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

        from vidyagym.capture import CaptureError, WindowCapture

        manifest = self.package(package)
        port = port or manifest.port
        key = (manifest.id, port)
        capture = _CAPTURES.get(key)
        if capture is None:
            width, height = (int(n) for n in (window or manifest.window).split("x"))
            capture = _CAPTURES[key] = WindowCapture(
                lambda: _game_pids(manifest, port), aspect=width / height
            )
        try:
            return capture.grab(shape)
        except CaptureError as exc:
            raise HostError(503, str(exc)) from None

    def methods(self, package: PackageRef) -> dict[str, Any]:
        from vidyagym.launch.methods import methods_json

        return methods_json(self.package(package))

    def games(self) -> dict[str, Any]:
        from vidyagym.games import list_games

        return {"games": list_games()}

    def scan(self, query: str) -> dict[str, Any]:
        from vidyagym.games import GameNotFound, scan_game

        try:
            return scan_game(query)
        except GameNotFound as exc:
            raise HostError(404, str(exc)) from None

    def packages(self) -> dict[str, Any]:
        workspace = self.workspace or Path.cwd()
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
        return {"instance": instance, "alive": False, **result}

    def install_mod(
        self, package: PackageRef, game_dir: str | Path | None = None
    ) -> dict[str, Any]:
        from vidyagym.package.install import place

        return place(self.package(package), game_dir)

    def runtime_check(self, package: PackageRef | None = None) -> Report:
        from vidyagym.launch.runtime import check

        return check(self.package(package) if package else None)

    def runtime_setup(
        self, package: PackageRef | None = None, log: Callable[[str], None] = print
    ) -> Report:
        from vidyagym.launch.runtime import setup

        return setup(self.package(package) if package else None, log=log)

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


def _game_pids(manifest: Manifest, port: int) -> list[int]:
    """The launched game (from its pidfile) plus anything running from the game directory."""

    from vidyagym.launch.methods import game_processes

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
    """What `Game.launch` recorded: method, command, log."""

    try:
        return json.loads(state_file(adapter_id, port, "json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
