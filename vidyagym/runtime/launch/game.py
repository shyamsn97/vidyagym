"""Run one package's game on this machine: find it, pick the launcher, guard it, start, stop."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol, Self
from urllib.parse import quote

from vidyagym.runtime.launch.guard import Guard, protected_dirs
from vidyagym.runtime.launch.launchers import (
    Launcher,
    ProtonLauncher,
    host_os,
    select_launcher,
)
from vidyagym.runtime.launch.methods import Choice, SteamMode, game_processes, resolve
from vidyagym.runtime.launch.run import (
    CLEAN,
    REBOOT_REQUIRED,
    RESTORE_FAILED,
    RUNNING,
    STOP_FAILED,
    STOPPING,
    RunTransaction,
)
from vidyagym.paths import games_dir, logs_dir
from vidyagym.runtime.specs import LaunchSpec
from vidyagym.schemas import Platform, parse_resolution


class LaunchError(RuntimeError):
    pass


class GameHandle(Protocol):
    """A started game: local (`LocalGame`) or on the host (`RemoteGame`)."""

    guard_report: dict[str, Any] | None

    def alive(self) -> bool: ...

    def log_tail(self, lines: int = 40) -> str: ...

    def stop(self) -> dict[str, Any]: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc: Any) -> None: ...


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
    spec: LaunchSpec, launcher: str | None = None, via: str | None = None
) -> str:
    """How `timing.fps_cap` is applied: game args, Proton's DXVK limiter, or MangoHud."""

    import shutil

    if spec.fps_cap_args:
        return "args"
    if via == "steam":
        raise LaunchError(
            f"{spec.id}: fps_cap with the steam launch method needs fps_cap_args"
        )
    chosen = select_launcher(spec.platform, host_os())
    if isinstance(chosen, ProtonLauncher):
        return "dxvk"
    if host_os() is Platform.LINUX and shutil.which("mangohud"):
        return "mangohud"
    raise LaunchError(
        f"{spec.id}: no way to cap the frame rate here; add fps_cap_args (the game's own "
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
            time.sleep(0.02)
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
        run: RunTransaction | None = None,
    ):
        self.process = process
        self.log_path = log_path
        self.pid = process.pid
        self.pidfile = pidfile
        self.guard = guard
        self.run = run
        self.guard_report: dict[str, Any] | None = None
        self.terminal_state: str | None = None
        self.adopted = isinstance(process, AdoptedProcess)
        if pidfile:
            text = f"{self.pid} adopted" if self.adopted else str(self.pid)
            pidfile.write_text(text, encoding="utf-8")

    def alive(self) -> bool:
        return _running(self.pid)

    def log_tail(self, lines: int = 40) -> str:
        return tail(self.log_path, lines)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def stop(self, timeout: float = 10) -> dict[str, Any]:
        run = self.run or _legacy_run(
            self.pidfile, self.pid, self.adopted, self.log_path
        )
        result = _stop_transaction(
            run,
            self.pid,
            self.adopted,
            timeout,
            pidfile=self.pidfile,
            guard=self.guard,
        )
        self.terminal_state = result["terminal_state"]
        self.guard_report = result.get("guard")
        if self.terminal_state == CLEAN:
            self.guard = None
        return result


class Game:
    """One package's game on this machine."""

    def __init__(
        self,
        spec: LaunchSpec,
        *,
        game_dir: str | Path | None = None,
        launcher: str | None = None,
        via: str | None = None,
        window: str | Sequence[int] | None = None,
        fps_cap: float | None = None,
    ):
        if not isinstance(spec, LaunchSpec) and hasattr(spec, "launch_spec"):
            spec = spec.launch_spec()
        self.spec = spec
        self.game_dir = (
            Path(game_dir).expanduser().resolve()
            if game_dir
            else next((path for path in spec.game_dirs if path.is_dir()), None)
        )
        self.launcher_name = launcher
        self.via = via
        self.fps_cap = fps_cap
        self.cap = fps_cap_mechanism(spec, launcher, via) if fps_cap else None
        try:
            self.window = parse_resolution(window) if window else spec.window
        except ValueError as exc:
            raise LaunchError(f"{spec.id}: window: {exc}") from None

    @property
    def id(self) -> str:
        return self.spec.id

    def method(self) -> Choice:
        """The launch method this game starts with (see `vidyagym.launch.methods`)."""

        return resolve(self.spec, self.via, launcher=self.launcher_name)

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
            assert self.fps_cap is not None and self.spec.fps_cap_args
            fps = f"{self.fps_cap:g}"
            args = [*args, *(a.replace("{fps}", fps) for a in self.spec.fps_cap_args)]
        if choice.method.steam is SteamMode.CLIENT:
            return steam_client_command(self.spec, launcher, args)
        self._require_launch()
        assert self.spec.command is not None
        command = expand_command(
            self.spec.command,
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
        if not self.spec.command:
            raise LaunchError(
                f"{self.id}: vidyagym.yaml has no launch command; start the game yourself"
            )

    def protected_dirs(self, launcher: Launcher | None = None) -> list[Path]:
        return protected_dirs(self.spec, self.game_dir, launcher)

    def launch(
        self,
        port: int | None = None,
        args: Sequence[str] = (),
        *,
        allow_multiple: bool = False,
    ) -> LocalGame:
        port = self.spec.port if port is None else port
        _reconcile_launch_slot(self.id, port)
        choice = self.method()
        launcher = choice.launcher
        assert launcher is not None
        mode = choice.method.steam
        if mode is SteamMode.CLIENT and self.cap in ("dxvk", "mangohud"):
            raise LaunchError(
                f"{self.id}: the Steam client starts this game, so fps_cap needs fps_cap_args"
            )
        command = launcher.wrap(self.command(port, args, choice))
        build_launch_key: str | None = None
        try:
            from vidyagym import ownership

            build_launch_key = ownership.require_launch_allowed(
                self.id, choice.name, command
            )
        except ownership.BuildOwnershipError as exc:
            raise LaunchError(str(exc)) from exc
        self._prepare_steam(launcher, mode)
        before: set[int] = set()
        if self.game_dir is not None:
            before = set(game_processes(self.game_dir))
            live = sorted(before)
            if live and (mode is SteamMode.CLIENT or not allow_multiple):
                wedged = _is_wedged(live[0])
                reason = (
                    "Steam would only bring it to the front"
                    if mode is SteamMode.CLIENT
                    else "run `vidyagym host stop --all` or stop it before relaunching"
                )
                if wedged:
                    reason = "the process is uninterruptible and a reboot is required"
                raise LaunchError(
                    f"{self.id} is already running (pid {live[0]}); stop it first, {reason}"
                )
        env = {
            **os.environ,
            **launcher.environment(self.id),
            "VIDYAGYM_BRIDGE_PORT": str(port),
            **self.cap_environment(),
        }
        if mode is SteamMode.ENV:
            env.update(steam_environment(self.spec, launcher))
        if self.game_dir:
            env["VIDYAGYM_GAME_DIR"] = str(self.game_dir)
        log_path = logs_dir() / f"{self.id}-{port}-{int(time.time())}.log"
        run = RunTransaction.create(
            state_file(self.id, port, "run.json"),
            adapter_id=self.id,
            port=port,
            method=choice.name,
            command=command,
            log=log_path,
            build_run_id=os.environ.get("VIDYAGYM_BUILD_RUN_ID"),
            build_launch_key=build_launch_key,
        )
        try:
            guard = self._guard(port, launcher)
            run.update(guard_path=str(guard.path))
        except BaseException as exc:
            signature = _record_build_launch_failure(run, exc)
            run.update(CLEAN, failure_signature=signature)
            raise
        log = log_path.open("wb")
        process: subprocess.Popen | AdoptedProcess | None = None
        try:
            process = subprocess.Popen(
                command,
                cwd=self.spec.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            report = guard.restore(settle=0)
            error = LaunchError(f"could not start {command[0]!r}: {exc}")
            signature = _record_build_launch_failure(run, error)
            run.update(CLEAN, guard_report=report, failure_signature=signature)
            raise error from exc
        finally:
            log.close()
        try:
            run.update(
                RUNNING,
                pid=process.pid,
                process_group=sys.platform != "win32",
                adopted=False,
            )
            if mode is SteamMode.CLIENT:
                process = self._adopt(process, before)
                run.update(
                    RUNNING, pid=process.pid, process_group=False, adopted=True
                )
            return LocalGame(
                process,
                log_path,
                state_file(self.id, port, "pid"),
                guard,
                run,
            )
        except BaseException as exc:
            assert process is not None
            result = _stop_transaction(
                run,
                process.pid,
                isinstance(process, AdoptedProcess),
                10,
                pidfile=state_file(self.id, port, "pid"),
                guard=guard,
            )
            if result["terminal_state"] != CLEAN:
                error = LaunchError(
                    f"{self.id} launch cleanup ended in {result['terminal_state']}"
                )
                signature = _record_build_launch_failure(
                    run, error, terminal=result["terminal_state"]
                )
                run.update(failure_signature=signature)
                raise error
            signature = _record_build_launch_failure(run, exc)
            run.update(failure_signature=signature)
            raise

    def _prepare_steam(self, launcher: Launcher, mode: SteamMode) -> None:
        from vidyagym.runtime.launch.runtime import SetupError, ensure_native_steam

        if mode is not SteamMode.NONE:
            try:
                ensure_native_steam()
            except SetupError as exc:
                raise LaunchError(f"{self.id}: {exc}") from exc

    def _adopt(
        self, starter: subprocess.Popen, before: set[int]
    ) -> AdoptedProcess:
        """Wait for the process Steam starts inside the game directory."""

        assert self.game_dir is not None
        deadline = time.monotonic() + self.spec.ready_timeout_s
        while time.monotonic() < deadline:
            found = [p for p in game_processes(self.game_dir, {starter.pid}) if p not in before]
            if found:
                return AdoptedProcess(found[0])
            time.sleep(0.05)
        with suppress(OSError):
            starter.kill()
        with suppress(subprocess.TimeoutExpired):
            starter.wait(timeout=2)
        raise LaunchError(
            f"Steam did not start {self.id} within {self.spec.ready_timeout_s:g}s "
            f"(no process running from {self.game_dir})"
        )

    def _guard(self, port: int, launcher: Launcher) -> Guard:
        path = state_file(self.id, port, "guard")
        leftover = Guard.load(path)
        if leftover is not None:
            raise LaunchError(
                f"{self.id}-{port} has an unfinished launch guard; stop or repair it first"
            )
        return Guard.take(
            path, self.protected_dirs(launcher), self.game_dir, self.spec.game_writes
        )

    def stop_leftovers(self, timeout: float = 10) -> list[int]:
        return stop_leftovers(self.id, timeout, game_dir=self.game_dir)


def steam_environment(spec: LaunchSpec, launcher: Launcher) -> dict[str, str]:
    """What a game started outside Steam needs to find its Steam app."""

    app = str(spec.steam_app)
    env = {"SteamAppId": app, "SteamGameId": app}
    if isinstance(launcher, ProtonLauncher) and "VIDYAGYM_UMU_GAMEID" not in os.environ:
        env.update({"GAMEID": f"umu-{app}", "STORE": "steam"})
    return env


def steam_client_command(
    spec: LaunchSpec, launcher: Launcher, args: Sequence[str] = ()
) -> list[str]:
    """Ask the Steam client to start the game (it returns once Steam has the request)."""

    app = str(spec.steam_app)
    if host_os() is Platform.MACOS:
        url = f"steam://run/{app}"
        if args:
            url += "//" + quote(" ".join(args)) + "/"
        return ["open", "-g", url]
    from vidyagym.runtime.launch.runtime import native_steam_exe

    return [native_steam_exe() or "steam", "-applaunch", app, *args]


def _read_pidfile(path: Path) -> tuple[int, bool] | None:
    try:
        pid, *rest = path.read_text(encoding="utf-8").split()
        return int(pid), "adopted" in rest
    except (OSError, ValueError):
        return None


def _process_state(pid: int) -> str | None:
    if sys.platform == "win32":
        return None
    try:
        out = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out or None


def _is_wedged(pid: int) -> bool:
    """True for uninterruptible states such as macOS ``U`` and ``UEs``."""

    state = _process_state(pid)
    return bool(state and state.startswith("U"))


def _stop_pid(pid: int, adopted: bool, timeout: float) -> bool:
    """SIGTERM the game (its process group, unless Steam started it), then SIGKILL and verify."""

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
        time.sleep(0.02)
    if _running(pid):
        with suppress(ProcessLookupError, PermissionError):
            send(signal.SIGKILL)
        kill_deadline = time.monotonic() + min(timeout, 2.0)
        while _running(pid) and time.monotonic() < kill_deadline:
            time.sleep(0.02)
    return not _running(pid)


def _ports(adapter_id: str, suffix: str) -> list[Path]:
    prefix = f"{adapter_id}-"
    return [
        p
        for p in games_dir().glob(state_file(adapter_id, "*", suffix).name)
        if p.name[len(prefix) : -len(suffix) - 1].isdigit()
    ]


def _legacy_run(
    pidfile: Path | None,
    pid: int,
    adopted: bool,
    log_path: Path,
) -> RunTransaction:
    """Give pre-transaction handles a durable record before attempting cleanup."""

    if pidfile is None:
        raise LaunchError("cannot stop an untracked game without a pidfile")
    stem = pidfile.name.removesuffix(".pid")
    adapter_id, _, port_text = stem.rpartition("-")
    run = RunTransaction.create(
        pidfile.with_name(f"{stem}.run.json"),
        adapter_id=adapter_id or stem,
        port=int(port_text) if port_text.isdigit() else 0,
        method="legacy",
        command=[],
        log=log_path,
    )
    run.update(
        RUNNING,
        pid=pid,
        process_group=not adopted and sys.platform != "win32",
        adopted=adopted,
    )
    return run


def _stop_transaction(
    run: RunTransaction,
    pid: int,
    adopted: bool,
    timeout: float,
    *,
    pidfile: Path | None,
    guard: Guard | None,
) -> dict[str, Any]:
    """Stop, verify death, and only then restore the matching guard."""

    if run.state.get("state") == CLEAN:
        return {
            "stopped": None,
            "alive": False,
            "pid": pid,
            "process_state": None,
            "terminal_state": CLEAN,
            "guard": run.state.get("guard_report"),
        }
    death_confirmed = bool(run.state.get("death_confirmed"))
    run.update(
        STOPPING,
        process_state=None if death_confirmed else _process_state(pid),
    )
    stopped = (
        _stop_pid(pid, adopted, timeout)
        if not death_confirmed and _running(pid)
        else False
    )
    alive = not death_confirmed and _running(pid)
    process_state = _process_state(pid) if alive else None
    if alive:
        terminal = REBOOT_REQUIRED if _is_wedged(pid) else STOP_FAILED
        signature = _record_build_launch_failure(run, terminal, terminal=terminal)
        run.update(
            terminal, process_state=process_state, failure_signature=signature
        )
        return {
            "stopped": None,
            "alive": True,
            "pid": pid,
            "process_state": process_state,
            "wedged": terminal == REBOOT_REQUIRED,
            "terminal_state": terminal,
            "guard": None,
        }

    run.update(STOPPING, death_confirmed=True, process_state=None)
    if pidfile is not None:
        pidfile.unlink(missing_ok=True)
    guard_path = run.state.get("guard_path")
    guard = guard or Guard.load(Path(guard_path)) if guard_path else guard
    report: dict[str, Any] | None = None
    if guard is not None:
        try:
            report = guard.restore()
        except Exception as exc:
            run.update(RESTORE_FAILED, restore_error=f"{type(exc).__name__}: {exc}")
            return {
                "stopped": pid if stopped else None,
                "alive": False,
                "pid": pid,
                "process_state": None,
                "terminal_state": RESTORE_FAILED,
                "guard": None,
                "error": str(exc),
            }
    run.update(CLEAN, process_state=None, guard_report=report)
    return {
        "stopped": pid if stopped else None,
        "alive": False,
        "pid": pid,
        "process_state": None,
        "terminal_state": CLEAN,
        "guard": report,
    }


def _record_build_launch_failure(
    run: RunTransaction,
    failure: BaseException | str,
    *,
    terminal: str | None = None,
) -> str:
    """Persist a normalized failure in both the launch and owning build transactions."""

    from vidyagym import ownership

    signature = ownership.normalize_failure(failure)
    if run.state.get("build_run_id") and ownership.active_run_id():
        signature = ownership.record_launch_failure(
            str(run.state["adapter_id"]),
            str(run.state.get("method") or "unknown"),
            run.state.get("build_launch_key"),
            failure,
            terminal=terminal,
        )
    return signature


def _reconcile_launch_slot(adapter_id: str, port: int) -> None:
    """Refuse a live prior transaction and finish a dead one's restoration."""

    pidfile = state_file(adapter_id, port, "pid")
    run = RunTransaction.load(state_file(adapter_id, port, "run.json"))
    found = _read_pidfile(pidfile)
    if pidfile.exists() and found is None:
        raise LaunchError(
            f"{adapter_id}-{port} has an unreadable pidfile; refusing an unsafe relaunch"
        )
    if (
        found is None
        and run is not None
        and run.state.get("state") != CLEAN
        and isinstance(run.state.get("pid"), int)
    ):
        found = (run.state["pid"], bool(run.state.get("adopted")))
    if found is not None and _running(found[0]):
        process_state = _process_state(found[0])
        terminal = (
            REBOOT_REQUIRED
            if process_state and process_state.startswith("U")
            else STOP_FAILED
        )
        if run is not None:
            run.update(terminal, process_state=process_state)
        detail = (
            " is uninterruptible; reboot is required"
            if terminal == REBOOT_REQUIRED
            else " is still running"
        )
        raise LaunchError(
            f"{adapter_id}-{port} is already running with unfinished pid "
            f"{found[0]}{detail}"
        )
    guard = Guard.load(state_file(adapter_id, port, "guard"))
    if found is not None or (
        run is not None
        and run.state.get("state") != CLEAN
        and run.state.get("pid") is not None
    ):
        result = stop_local(adapter_id, port, timeout=0)
        if result["terminal_state"] != CLEAN:
            raise LaunchError(
                f"{adapter_id}-{port} cannot launch: {result['terminal_state']}"
            )
    elif guard is not None:
        raise LaunchError(
            f"{adapter_id}-{port} has a guard without process identity; "
            "refusing to restore or relaunch"
        )


def stop_local(adapter_id: str, port: int | str, timeout: float = 10) -> dict[str, Any]:
    """Stop the game a previous command left running on `port`, and undo what it changed."""

    pidfile = state_file(adapter_id, port, "pid")
    run_path = state_file(adapter_id, port, "run.json")
    run = RunTransaction.load(run_path)
    found = _read_pidfile(pidfile)
    if (
        found is None
        and run is not None
        and run.state.get("state") != CLEAN
        and isinstance(run.state.get("pid"), int)
    ):
        found = (run.state["pid"], bool(run.state.get("adopted")))
    if found is None:
        guard = Guard.load(state_file(adapter_id, port, "guard"))
        terminal = CLEAN if guard is None else STOP_FAILED
        if run is not None:
            run.update(terminal)
        return {
            "stopped": None,
            "alive": False,
            "terminal_state": terminal,
            "guard": None,
            **(
                {"error": "guard retained because process death cannot be confirmed"}
                if guard is not None
                else {}
            ),
        }
    if run is None:
        run = RunTransaction.create(
            run_path,
            adapter_id=adapter_id,
            port=int(port),
            method="legacy",
            command=[],
            log=Path(""),
        )
        run.update(
            RUNNING,
            pid=found[0],
            process_group=not found[1] and sys.platform != "win32",
            adopted=found[1],
            guard_path=str(state_file(adapter_id, port, "guard")),
        )
    return _stop_transaction(
        run,
        found[0],
        found[1],
        timeout,
        pidfile=pidfile,
        guard=Guard.load(state_file(adapter_id, port, "guard")),
    )


def stop_leftovers(
    adapter_id: str,
    timeout: float = 10,
    *,
    game_dir: Path | None = None,
) -> list[int]:
    """Stop local games of this package that outlived the command that launched them, and
    undo what they changed."""

    stopped: list[int] = []
    seen: set[int] = set()
    for pidfile in _ports(adapter_id, "pid"):
        found = _read_pidfile(pidfile)
        if found is None:
            raise LaunchError(
                f"{pidfile.stem} has an unreadable pidfile; refusing unsafe cleanup"
            )
        seen.add(found[0])
        port = int(pidfile.stem.rpartition("-")[2])
        result = stop_local(adapter_id, port, timeout)
        if result["terminal_state"] != CLEAN:
            raise LaunchError(
                f"{adapter_id}-{port} stop ended in {result['terminal_state']}"
            )
        if result["stopped"] is not None:
            stopped.append(found[0])
    if game_dir is not None:
        for pid in game_processes(game_dir):
            if pid in seen:
                continue
            if _stop_pid(pid, adopted=True, timeout=timeout):
                stopped.append(pid)
            elif _running(pid):
                terminal = REBOOT_REQUIRED if _is_wedged(pid) else STOP_FAILED
                raise LaunchError(f"{adapter_id} pid {pid} stop ended in {terminal}")
    return stopped


def _running(pid: int) -> bool:
    with suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
