"""Launch-slot state files, transaction stop/reconciliation, and leftover cleanup."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vidyagym.paths import games_dir
from vidyagym.runtime.launch.guard import Guard
from vidyagym.runtime.launch.methods import game_processes
from vidyagym.runtime.launch.run import (
    CLEAN,
    REBOOT_REQUIRED,
    RESTORE_FAILED,
    RUNNING,
    STOP_FAILED,
    STOPPING,
    RunTransaction,
)
from vidyagym.runtime.process import ProcessControl


def state_file(
    adapter_id: str,
    port: int | str,
    suffix: str,
    *,
    root: Path | None = None,
) -> Path:
    base = root if root is not None else games_dir()
    return base / f"{adapter_id}-{port}.{suffix}"


def read_pidfile(path: Path) -> tuple[int, bool] | None:
    try:
        pid, *rest = path.read_text(encoding="utf-8").split()
        return int(pid), "adopted" in rest
    except (OSError, ValueError):
        return None


def slot_files(
    adapter_id: str, suffix: str, *, root: Path | None = None
) -> list[Path]:
    base = root if root is not None else games_dir()
    prefix = f"{adapter_id}-"
    return [
        p
        for p in base.glob(state_file(adapter_id, "*", suffix, root=base).name)
        if p.name[len(prefix) : -len(suffix) - 1].isdigit()
    ]


def record_build_launch_failure(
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


class LaunchSlotStore:
    """Owns launch-slot pidfiles, `RunTransaction` stops, reconciliation, and leftover cleanup."""

    def __init__(
        self,
        *,
        games_dir_fn: Callable[[], Path] = games_dir,
        is_running: Callable[[int], bool] = ProcessControl.is_running,
        is_group_running: Callable[[int], bool] = ProcessControl.is_group_running,
        process_state: Callable[[int], str | None] = ProcessControl.process_state,
        is_wedged: Callable[[int], bool] | None = None,
        stop_tree: Callable[[int, bool, float], bool] = ProcessControl.stop_tree,
        guard_cls: type[Guard] = Guard,
        game_processes_fn: Callable[[Path], list[int]] = game_processes,
    ) -> None:
        self._games_dir = games_dir_fn
        self._is_running = is_running
        self._is_group_running = is_group_running
        self._process_state = process_state
        self._is_wedged = is_wedged or (
            lambda pid: bool((s := process_state(pid)) and s.startswith("U"))
        )
        self._stop_tree = stop_tree
        self._guard_cls = guard_cls
        self._game_processes = game_processes_fn

    def state_file(self, adapter_id: str, port: int | str, suffix: str) -> Path:
        return state_file(adapter_id, port, suffix, root=self._games_dir())

    def slot_files(self, adapter_id: str, suffix: str) -> list[Path]:
        return slot_files(adapter_id, suffix, root=self._games_dir())

    @staticmethod
    def legacy_run(
        pidfile: Path | None,
        pid: int,
        adopted: bool,
        log_path: Path,
    ) -> RunTransaction:
        from vidyagym.runtime.launch.game import LaunchError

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

    def stop_transaction(
        self,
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
            process_state=None if death_confirmed else self._process_state(pid),
        )

        def target_alive() -> bool:
            return self._is_running(pid) or (
                not adopted and self._is_group_running(pid)
            )

        stopped = (
            self._stop_tree(pid, adopted, timeout)
            if not death_confirmed and target_alive()
            else False
        )
        alive = not death_confirmed and target_alive()
        process_state = self._process_state(pid) if alive else None
        if alive:
            terminal = REBOOT_REQUIRED if self._is_wedged(pid) else STOP_FAILED
            signature = record_build_launch_failure(run, terminal, terminal=terminal)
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
        guard = guard or self._guard_cls.load(Path(guard_path)) if guard_path else guard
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

    def reconcile(self, adapter_id: str, port: int) -> None:
        """Refuse a live prior transaction and finish a dead one's restoration."""
        from vidyagym.runtime.launch.game import LaunchError

        pidfile = self.state_file(adapter_id, port, "pid")
        run = RunTransaction.load(self.state_file(adapter_id, port, "run.json"))
        found = read_pidfile(pidfile)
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
        if found is not None and self._is_running(found[0]):
            process_state = self._process_state(found[0])
            if (
                run is not None
                and run.state.get("state") == RUNNING
                and not (process_state and process_state.startswith("U"))
            ):
                raise LaunchError(
                    f"{adapter_id}-{port} is already running (pid {found[0]}); "
                    "attach to it or stop it (`vidyagym host stop --all`) before relaunching"
                )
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
        guard = self._guard_cls.load(self.state_file(adapter_id, port, "guard"))
        if found is not None or (
            run is not None
            and run.state.get("state") != CLEAN
            and run.state.get("pid") is not None
        ):
            result = self.stop_local(adapter_id, port, timeout=0)
            if result["terminal_state"] != CLEAN:
                raise LaunchError(
                    f"{adapter_id}-{port} cannot launch: {result['terminal_state']}"
                )
        elif guard is not None:
            raise LaunchError(
                f"{adapter_id}-{port} has a guard without process identity; "
                "refusing to restore or relaunch"
            )

    def stop_local(
        self, adapter_id: str, port: int | str, timeout: float = 10
    ) -> dict[str, Any]:
        """Stop the game a previous command left running on `port`, and undo what it changed."""
        pidfile = self.state_file(adapter_id, port, "pid")
        run_path = self.state_file(adapter_id, port, "run.json")
        run = RunTransaction.load(run_path)
        found = read_pidfile(pidfile)
        if (
            found is None
            and run is not None
            and run.state.get("state") != CLEAN
            and isinstance(run.state.get("pid"), int)
        ):
            found = (run.state["pid"], bool(run.state.get("adopted")))
        if found is None:
            guard = self._guard_cls.load(self.state_file(adapter_id, port, "guard"))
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
                guard_path=str(self.state_file(adapter_id, port, "guard")),
            )
        return self.stop_transaction(
            run,
            found[0],
            found[1],
            timeout,
            pidfile=pidfile,
            guard=self._guard_cls.load(self.state_file(adapter_id, port, "guard")),
        )

    def stop_leftovers(
        self,
        adapter_id: str,
        timeout: float = 10,
        *,
        game_dir: Path | None = None,
    ) -> list[int]:
        """Stop local games of this package that outlived the command that launched them."""
        from vidyagym.runtime.launch.game import LaunchError

        stopped: list[int] = []
        seen: set[int] = set()
        for pidfile in self.slot_files(adapter_id, "pid"):
            found = read_pidfile(pidfile)
            if found is None:
                raise LaunchError(
                    f"{pidfile.stem} has an unreadable pidfile; refusing unsafe cleanup"
                )
            seen.add(found[0])
            port = int(pidfile.stem.rpartition("-")[2])
            result = self.stop_local(adapter_id, port, timeout)
            if result["terminal_state"] != CLEAN:
                raise LaunchError(
                    f"{adapter_id}-{port} stop ended in {result['terminal_state']}"
                )
            if result["stopped"] is not None:
                stopped.append(found[0])
        if game_dir is not None:
            for pid in self._game_processes(game_dir):
                if pid in seen:
                    continue
                if self._stop_tree(pid, True, timeout):
                    stopped.append(pid)
                elif self._is_running(pid):
                    terminal = (
                        REBOOT_REQUIRED if self._is_wedged(pid) else STOP_FAILED
                    )
                    raise LaunchError(f"{adapter_id} pid {pid} stop ended in {terminal}")
        return stopped


__all__ = [
    "LaunchSlotStore",
    "read_pidfile",
    "record_build_launch_failure",
    "slot_files",
    "state_file",
]
