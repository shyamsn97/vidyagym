"""Run one package's game on this machine: find it, pick the launcher, guard it, start, stop."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol, Self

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
    RUNNING,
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
        resolved_dir = (
            Path(game_dir).expanduser().resolve()
            if game_dir
            else next((path for path in spec.game_dirs if path.is_dir()), None)
        )
        if resolved_dir is None and spec.steam_app is not None:
            from vidyagym.runtime.launch.runtime import find_steam_game_dir

            resolved_dir = find_steam_game_dir(spec.steam_app)
        self.game_dir = resolved_dir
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
            env.update(
                steam_environment(
                    self.spec,
                    launcher,
                    game_dir=self.game_dir,
                    base_env=env,
                )
            )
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


def _linux_steam_library_dirs(game_dir: Path | None = None) -> list[str]:
    from vidyagym.runtime.launch.steam_env import linux_steam_library_dirs

    return linux_steam_library_dirs(game_dir)


def steam_environment(
    spec: LaunchSpec,
    launcher: Launcher,
    *,
    game_dir: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    from vidyagym.runtime.launch.steam_env import SteamRuntime

    return SteamRuntime.environment(
        spec,
        launcher,
        game_dir=game_dir,
        base_env=base_env,
        platform=host_os(),
    )


def steam_client_command(
    spec: LaunchSpec, launcher: Launcher, args: Sequence[str] = ()
) -> list[str]:
    from vidyagym.runtime.launch.steam_env import SteamRuntime

    return SteamRuntime.client_command(spec, launcher, args, platform=host_os())


def _slot_store():
    from vidyagym.runtime.launch.transactions import LaunchSlotStore

    return LaunchSlotStore(
        games_dir_fn=games_dir,
        is_running=_running,
        is_group_running=_group_running,
        process_state=_process_state,
        is_wedged=_is_wedged,
        stop_tree=_stop_pid,
        guard_cls=Guard,
        game_processes_fn=game_processes,
    )


def _read_pidfile(path: Path) -> tuple[int, bool] | None:
    from vidyagym.runtime.launch.transactions import read_pidfile

    return read_pidfile(path)


def _process_state(pid: int) -> str | None:
    from vidyagym.runtime.process import ProcessControl

    return ProcessControl.process_state(pid)


def _is_wedged(pid: int) -> bool:
    state = _process_state(pid)
    return bool(state and state.startswith("U"))


def _group_running(pgid: int) -> bool:
    from vidyagym.runtime.process import ProcessControl

    return ProcessControl.is_group_running(pgid)


def _stop_pid(pid: int, adopted: bool, timeout: float) -> bool:
    from vidyagym.runtime.process import ProcessControl

    return ProcessControl.stop_tree(pid, adopted, timeout)


def _ports(adapter_id: str, suffix: str) -> list[Path]:
    return _slot_store().slot_files(adapter_id, suffix)


def _legacy_run(
    pidfile: Path | None,
    pid: int,
    adopted: bool,
    log_path: Path,
) -> RunTransaction:
    from vidyagym.runtime.launch.transactions import LaunchSlotStore

    return LaunchSlotStore.legacy_run(pidfile, pid, adopted, log_path)


def _stop_transaction(
    run: RunTransaction,
    pid: int,
    adopted: bool,
    timeout: float,
    *,
    pidfile: Path | None,
    guard: Guard | None,
) -> dict[str, Any]:
    return _slot_store().stop_transaction(
        run, pid, adopted, timeout, pidfile=pidfile, guard=guard
    )


def _record_build_launch_failure(
    run: RunTransaction,
    failure: BaseException | str,
    *,
    terminal: str | None = None,
) -> str:
    from vidyagym.runtime.launch.transactions import record_build_launch_failure

    return record_build_launch_failure(run, failure, terminal=terminal)


def _reconcile_launch_slot(adapter_id: str, port: int) -> None:
    _slot_store().reconcile(adapter_id, port)


def stop_local(adapter_id: str, port: int | str, timeout: float = 10) -> dict[str, Any]:
    return _slot_store().stop_local(adapter_id, port, timeout)


def stop_leftovers(
    adapter_id: str,
    timeout: float = 10,
    *,
    game_dir: Path | None = None,
) -> list[int]:
    return _slot_store().stop_leftovers(adapter_id, timeout, game_dir=game_dir)


def _running(pid: int) -> bool:
    from vidyagym.runtime.process import ProcessControl

    return ProcessControl.is_running(pid)
