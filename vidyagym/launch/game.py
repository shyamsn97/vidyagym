"""Run one package's game on this machine: find it, pick the launcher, guard it, start, stop."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from vidyagym.launch.guard import Guard, protected_dirs
from vidyagym.launch.launchers import (
    CrossOverLauncher,
    Launcher,
    ProtonLauncher,
    host_os,
    select_launcher,
)
from vidyagym.launch.methods import Choice, SteamMode, game_processes, resolve
from vidyagym.package.manifest import Manifest, Platform, parse_resolution
from vidyagym.paths import games_dir, logs_dir


class LaunchError(RuntimeError):
    pass


class GameHandle(Protocol):
    """A started game: local (`LocalGame`) or on the host (`RemoteGame`)."""

    guard_report: dict[str, Any] | None

    def alive(self) -> bool: ...

    def log_tail(self, lines: int = 40) -> str: ...

    def stop(self) -> None: ...


def expand_command(
    command: list[str],
    *,
    game_dir: Path | None,
    port: int,
    steam: str = "steam",
    window: tuple[int, int] = (1280, 720),
) -> list[str]:
    values = {
        "{port}": str(port),
        "{game_dir}": str(game_dir) if game_dir else "",
        "{python}": sys.executable,
        "{steam}": steam,
        "{width}": str(window[0]),
        "{height}": str(window[1]),
    }
    expanded = []
    for part in command:
        if "{game_dir}" in part and game_dir is None:
            raise LaunchError(
                "launch command uses {game_dir} but the game directory was not found; "
                "run `vidyagym install` or pass --game-dir"
            )
        for key, value in values.items():
            part = part.replace(key, value)
        expanded.append(part)
    return expanded


def tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def fps_cap_mechanism(
    manifest: Manifest, launcher: str | None = None, via: str | None = None
) -> str:
    """How `timing.fps_cap` is applied: the game's own `fps_cap_args`, DXVK's limiter under
    CrossOver or Proton, or MangoHud on Linux. Raises `LaunchError` when none applies."""

    import shutil

    if manifest.fps_cap_args:
        return "args"
    if via == "steam":
        raise LaunchError(
            f"{manifest.id}: fps_cap with the steam launch method needs fps_cap_args"
        )
    chosen = select_launcher(manifest.platform, host_os(), override=launcher)
    if isinstance(chosen, (CrossOverLauncher, ProtonLauncher)):
        return "dxvk"
    if host_os() is Platform.LINUX and shutil.which("mangohud"):
        return "mangohud"
    raise LaunchError(
        f"{manifest.id}: no way to cap the frame rate here; add fps_cap_args (the game's own "
        "frame limiter) to vidyagym.yaml"
    )


def state_file(adapter_id: str, port: int | str, suffix: str) -> Path:
    """`~/.vidyagym/games/<id>-<port>.<suffix>`: the pidfile and guard of a launched game."""

    return games_dir() / f"{adapter_id}-{port}.{suffix}"


class AdoptedProcess:
    """A game process another program (the Steam client) started: not our child, and not the
    leader of its own process group."""

    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is None and not _running(self.pid):
            self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout or 0)
            time.sleep(0.1)
        return self.returncode or 0

    def terminate(self) -> None:
        os.kill(self.pid, signal.SIGTERM)

    def kill(self) -> None:
        os.kill(self.pid, signal.SIGKILL)


class LocalGame:
    def __init__(
        self,
        process: subprocess.Popen | AdoptedProcess,
        log_path: Path,
        pidfile: Path | None = None,
        guard: Guard | None = None,
    ):
        self.process = process
        self.log_path = log_path
        self.pid = process.pid
        self.pidfile = pidfile
        self.guard = guard
        self.guard_report: dict[str, Any] | None = None
        self.adopted = isinstance(process, AdoptedProcess)
        if pidfile:
            text = f"{self.pid} adopted" if self.adopted else str(self.pid)
            pidfile.write_text(text, encoding="utf-8")

    def alive(self) -> bool:
        return self.process.poll() is None

    def log_tail(self, lines: int = 40) -> str:
        return tail(self.log_path, lines)

    def stop(self, timeout: float = 10) -> None:
        self._kill(timeout)
        if self.guard is not None:
            self.guard_report = self.guard.restore()
            self.guard = None

    def _kill(self, timeout: float) -> None:
        if self.pidfile:
            self.pidfile.unlink(missing_ok=True)
        if self.process.poll() is not None:
            return
        group = not self.adopted and sys.platform != "win32"
        try:
            if group:
                os.killpg(self.process.pid, signal.SIGTERM)
            else:
                self.process.terminate()
            self.process.wait(timeout=timeout)
        except (ProcessLookupError, PermissionError):
            return
        except subprocess.TimeoutExpired:
            if group:
                os.killpg(self.process.pid, signal.SIGKILL)
            else:
                self.process.kill()
            self.process.wait(timeout=timeout)


class Game:
    """One package's game on this machine."""

    def __init__(
        self,
        manifest: Manifest,
        *,
        game_dir: str | Path | None = None,
        launcher: str | None = None,
        via: str | None = None,
        window: str | Sequence[int] | None = None,
        fps_cap: float | None = None,
    ):
        from vidyagym.package.package import Package

        self.manifest = manifest
        self.game_dir = Package(manifest).game_dir(game_dir)
        self.launcher_name = launcher
        self.via = via
        self.fps_cap = fps_cap
        self.cap = fps_cap_mechanism(manifest, launcher, via) if fps_cap else None
        try:
            self.window = parse_resolution(window or manifest.window)
        except ValueError as exc:
            raise LaunchError(f"{manifest.id}: window: {exc}") from None

    @property
    def id(self) -> str:
        return self.manifest.id

    def method(self) -> Choice:
        """The launch method this game starts with (see `vidyagym.launch.methods`)."""

        return resolve(self.manifest, self.via, launcher=self.launcher_name)

    def launcher(self) -> Launcher:
        launcher = self.method().launcher
        assert launcher is not None
        return launcher

    def command(
        self, port: int, args: Sequence[str] = (), choice: Choice | None = None
    ) -> list[str]:
        """What the method runs: the manifest launch command with {port}, {game_dir},
        {python}, {steam}, {width}, {height} filled in and `args` appended, or the Steam
        client's launch."""

        choice = choice or self.method()
        launcher = choice.launcher
        assert launcher is not None
        if self.cap == "args":
            assert self.fps_cap is not None and self.manifest.fps_cap_args
            fps = f"{self.fps_cap:g}"
            args = [*args, *(a.replace("{fps}", fps) for a in self.manifest.fps_cap_args)]
        if choice.method.steam is SteamMode.CLIENT:
            return steam_client_command(self.manifest, launcher, args)
        self._require_launch()
        assert self.manifest.launch is not None
        command = expand_command(
            self.manifest.launch,
            game_dir=self.game_dir,
            port=port,
            steam=launcher.steam_exe,
            window=self.window,
        ) + list(args)
        return ["mangohud", *command] if self.cap == "mangohud" else command

    def cap_environment(self) -> dict[str, str]:
        """Environment that applies `fps_cap` (DXVK's limiter, or MangoHud's)."""

        if self.fps_cap is None:
            return {}
        fps = str(max(1, round(self.fps_cap)))
        if self.cap == "dxvk":
            return {"DXVK_FRAME_RATE": fps}
        if self.cap == "mangohud":
            return {"MANGOHUD_CONFIG": f"fps_limit={fps}"}
        return {}

    def _require_launch(self) -> None:
        if not self.manifest.launch:
            raise LaunchError(
                f"{self.id}: vidyagym.yaml has no launch command; start the game yourself"
            )

    def protected_dirs(self, launcher: Launcher | None = None) -> list[Path]:
        return protected_dirs(self.manifest, self.game_dir, launcher)

    def launch(self, port: int | None = None, args: Sequence[str] = ()) -> LocalGame:
        port = port or self.manifest.port
        choice = self.method()
        launcher = choice.launcher
        assert launcher is not None
        mode = choice.method.steam
        if mode is SteamMode.CLIENT and self.cap in ("dxvk", "mangohud"):
            raise LaunchError(
                f"{self.id}: the Steam client starts this game, so fps_cap needs fps_cap_args"
            )
        command = launcher.wrap(self.command(port, args, choice))
        self._prepare_steam(launcher, mode)
        before: set[int] = set()
        if mode is SteamMode.CLIENT:
            assert self.game_dir is not None
            before = set(game_processes(self.game_dir))
            if before:
                raise LaunchError(
                    f"{self.id} is already running (pid {min(before)}); stop it first, "
                    "Steam would only bring it to the front"
                )
        env = {
            **os.environ,
            **launcher.environment(self.id),
            "VIDYAGYM_BRIDGE_PORT": str(port),
            **self.cap_environment(),
        }
        if mode is SteamMode.ENV:
            env.update(steam_environment(self.manifest, launcher))
        if self.game_dir:
            env["VIDYAGYM_GAME_DIR"] = str(self.game_dir)
        guard = self._guard(port, launcher)
        log_path = logs_dir() / f"{self.id}-{port}-{int(time.time())}.log"
        log = log_path.open("wb")
        try:
            process: subprocess.Popen | AdoptedProcess = subprocess.Popen(
                command,
                cwd=self.manifest.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            guard.restore(settle=0)
            raise LaunchError(f"could not start {command[0]!r}: {exc}") from exc
        finally:
            log.close()
        if mode is SteamMode.CLIENT:
            process = self._adopt(process, before, guard)
        state_file(self.id, port, "json").write_text(
            json.dumps(
                {"method": choice.name, "command": command, "log": str(log_path)}
            ),
            encoding="utf-8",
        )
        return LocalGame(process, log_path, state_file(self.id, port, "pid"), guard)

    def _prepare_steam(self, launcher: Launcher, mode: SteamMode) -> None:
        from vidyagym.launch.runtime import (
            SetupError,
            ensure_native_steam,
            ensure_session,
            ensure_steam,
        )

        if isinstance(launcher, CrossOverLauncher):
            if mode is SteamMode.NONE:
                ensure_session(launcher)
            else:
                ensure_steam(launcher)
        elif mode is not SteamMode.NONE:
            try:
                ensure_native_steam()
            except SetupError as exc:
                raise LaunchError(f"{self.id}: {exc}") from exc

    def _adopt(
        self, starter: subprocess.Popen, before: set[int], guard: Guard
    ) -> AdoptedProcess:
        """Wait for the process Steam starts inside the game directory."""

        assert self.game_dir is not None
        deadline = time.monotonic() + self.manifest.ready_timeout_s
        while time.monotonic() < deadline:
            found = [p for p in game_processes(self.game_dir, {starter.pid}) if p not in before]
            if found:
                return AdoptedProcess(found[0])
            time.sleep(0.5)
        with suppress(OSError):
            starter.kill()
        guard.restore(settle=0)
        raise LaunchError(
            f"Steam did not start {self.id} within {self.manifest.ready_timeout_s:g}s "
            f"(no process running from {self.game_dir})"
        )

    def _guard(self, port: int, launcher: Launcher) -> Guard:
        path = state_file(self.id, port, "guard")
        leftover = Guard.load(path)
        if leftover is not None:
            leftover.restore(settle=0)
        return Guard.take(
            path, self.protected_dirs(launcher), self.game_dir, self.manifest.game_writes
        )

    def stop_leftovers(self, timeout: float = 10) -> list[int]:
        return stop_leftovers(self.id, timeout)


def steam_environment(manifest: Manifest, launcher: Launcher) -> dict[str, str]:
    """What a game started outside Steam needs to find its Steam app."""

    app = str(manifest.steam_app)
    env = {"SteamAppId": app, "SteamGameId": app}
    if isinstance(launcher, ProtonLauncher) and "VIDYAGYM_UMU_GAMEID" not in os.environ:
        env.update({"GAMEID": f"umu-{app}", "STORE": "steam"})
    return env


def steam_client_command(
    manifest: Manifest, launcher: Launcher, args: Sequence[str] = ()
) -> list[str]:
    """Ask the Steam client to start the game (it returns once Steam has the request)."""

    app = str(manifest.steam_app)
    if isinstance(launcher, CrossOverLauncher):
        return [launcher.steam_exe, "-applaunch", app, *args]
    if host_os() is Platform.MACOS:
        url = f"steam://run/{app}"
        if args:
            url += "//" + quote(" ".join(args)) + "/"
        return ["open", "-g", url]
    from vidyagym.launch.runtime import native_steam_exe

    return [native_steam_exe() or "steam", "-applaunch", app, *args]


def _read_pidfile(path: Path) -> tuple[int, bool] | None:
    try:
        pid, *rest = path.read_text(encoding="utf-8").split()
        return int(pid), "adopted" in rest
    except (OSError, ValueError):
        return None


def _stop_pid(pid: int, adopted: bool, timeout: float) -> bool:
    """SIGTERM the game (its process group, unless Steam started it), then SIGKILL."""

    group = not adopted and sys.platform != "win32"

    def send(sig: int) -> None:
        os.killpg(pid, sig) if group else os.kill(pid, sig)

    try:
        send(signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False
    if sys.platform == "win32":
        return True
    deadline = time.monotonic() + timeout
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if _running(pid):
        with suppress(ProcessLookupError):
            send(signal.SIGKILL)
    return True


def _ports(adapter_id: str, suffix: str) -> list[Path]:
    prefix = f"{adapter_id}-"
    return [
        p
        for p in games_dir().glob(state_file(adapter_id, "*", suffix).name)
        if p.name[len(prefix) : -len(suffix) - 1].isdigit()
    ]


def stop_local(adapter_id: str, port: int | str, timeout: float = 10) -> dict[str, Any]:
    """Stop the game a previous command left running on `port`, and undo what it changed."""

    pidfile = state_file(adapter_id, port, "pid")
    found = _read_pidfile(pidfile)
    pidfile.unlink(missing_ok=True)
    stopped = found is not None and _stop_pid(*found, timeout)
    guard = Guard.load(state_file(adapter_id, port, "guard"))
    return {
        "stopped": found[0] if stopped and found else None,
        "guard": guard.restore() if guard is not None else None,
    }


def stop_leftovers(adapter_id: str, timeout: float = 10) -> list[int]:
    """Stop local games of this package that outlived the command that launched them, and
    undo what they changed."""

    stopped = []
    for pidfile in _ports(adapter_id, "pid"):
        found = _read_pidfile(pidfile)
        pidfile.unlink(missing_ok=True)
        if found is not None and _stop_pid(*found, timeout):
            stopped.append(found[0])
    for path in _ports(adapter_id, "guard"):
        guard = Guard.load(path)
        if guard is not None:
            guard.restore()
    return stopped


def _running(pid: int) -> bool:
    with suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
