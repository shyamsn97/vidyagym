"""OS-agnostic process inspection, ancestor protection, and process-tree teardown.

Pure stdlib (Linux `/proc` + `ps`, macOS `ps`, Windows `Win32_Process` + `taskkill`).
Shared by `runtime/launch/methods.py`, `runtime/launch/transactions.py`, and `game.py`.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

_RUNTIME_WRAPPERS = frozenset(
    {
        "wine",
        "wine64",
        "wine-preloader",
        "wine64-preloader",
        "wineserver",
        "proton",
        "umu-run",
        "java",
        "javaw",
        "dotnet",
        "mono",
        "mono-sgen",
        "love",
        "godot",
        "godot4",
        "reaper",
        "steam-launch-wrapper",
        "pv-adverb",
    }
)
_SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})


@dataclass(frozen=True)
class ProcessEntry:
    pid: int
    ppid: int
    command: str
    exe_path: str | None = None


def _norm_path(value: str, *, casefold: bool) -> str:
    cleaned = value.strip().strip('"').strip("'").replace("\\", "/")
    if len(cleaned) >= 3 and cleaned[1:3] == ":/" and cleaned[0].lower() == "z":
        cleaned = cleaned[2:]
    return cleaned.lower() if casefold else cleaned


def _dir_prefixes(game_dir: Path, *, casefold: bool) -> tuple[str, ...]:
    raw: list[str] = [str(game_dir)]
    try:
        resolved = str(game_dir.resolve())
        if resolved not in raw:
            raw.append(resolved)
    except OSError:
        pass
    out: list[str] = []
    for item in raw:
        norm = _norm_path(item, casefold=casefold).rstrip("/")
        if norm:
            prefix = norm + "/"
            if prefix not in out:
                out.append(prefix)
    return tuple(out)


def _is_inside_dir(path_str: str, prefixes: tuple[str, ...], *, casefold: bool) -> bool:
    norm = _norm_path(path_str, casefold=casefold)
    return any(norm.startswith(prefix) for prefix in prefixes)


def _exe_basename(exe_path: str | None, command: str) -> str:
    token = exe_path or ""
    if not token:
        stripped = command.lstrip()
        if stripped.startswith('"'):
            end = stripped.find('"', 1)
            token = stripped[1:end] if end > 1 else stripped.strip('"')
        else:
            token = stripped.split(None, 1)[0] if stripped else ""
    base = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def _is_runtime_wrapper(exe_path: str | None, command: str) -> bool:
    base = _exe_basename(exe_path, command)
    return (
        base in _RUNTIME_WRAPPERS
        or base.startswith("wine")
        or base.startswith("godot")
        or base.startswith("pressure-vessel")
    )


def command_runs_in_dir(
    command: str,
    exe_path: str | None,
    prefixes: tuple[str, ...],
    *,
    casefold: bool,
) -> bool:
    if "-applaunch" in command or "steam://" in command:
        return False
    if exe_path and _is_inside_dir(exe_path, prefixes, casefold=casefold):
        return True
    if _is_inside_dir(command, prefixes, casefold=casefold):
        return True
    base = _exe_basename(exe_path, command)
    if base in _SHELL_INTERPRETERS:
        rest = command.lstrip().split(None, 1)
        if len(rest) == 2:
            after_shell = rest[1].lstrip()
            if (
                after_shell
                and not after_shell.startswith("-")
                and _is_inside_dir(after_shell, prefixes, casefold=casefold)
            ):
                return True
    if _is_runtime_wrapper(exe_path, command):
        norm_cmd = _norm_path(command, casefold=casefold)
        if any(prefix in norm_cmd for prefix in prefixes):
            return True
    return False


def list_processes() -> list[tuple[int, int, str, str | None]]:
    """OS-agnostic `(pid, ppid, command, exe_path)` table using stdlib only."""
    if sys.platform == "win32":
        script = (
            "Get-CimInstance Win32_Process | "
            "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine | "
            "ConvertTo-Json -Compress"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=10,
            )
            raw = proc.stdout.strip()
            if not raw:
                return []
            data = json.loads(raw)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return []
        rows = data if isinstance(data, list) else [data]
        result: list[tuple[int, int, str, str | None]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            pid = row.get("ProcessId")
            ppid = row.get("ParentProcessId") or 0
            if not isinstance(pid, int):
                continue
            exe = row.get("ExecutablePath")
            cmd = row.get("CommandLine") or exe or ""
            result.append((pid, int(ppid), str(cmd), str(exe) if exe else None))
        return result

    try:
        out = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    is_linux = sys.platform.startswith("linux")
    result = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid, command = int(parts[0]), int(parts[1]), parts[2]
        exe: str | None = None
        if is_linux:
            try:
                exe = os.readlink(f"/proc/{pid}/exe")
            except OSError:
                exe = None
        result.append((pid, ppid, command, exe))
    return result


class ProcessTable:
    """In-memory snapshot of OS processes with safe ancestor-aware game matching."""

    def __init__(self, entries: Sequence[ProcessEntry]) -> None:
        self.entries = tuple(entries)
        self._ppid_by_pid = {e.pid: e.ppid for e in self.entries}

    @classmethod
    def from_rows(cls, rows: Sequence[tuple[int, int, str, str | None]]) -> ProcessTable:
        return cls([ProcessEntry(*row) for row in rows])

    @classmethod
    def snapshot(cls) -> ProcessTable:
        return cls.from_rows(list_processes())

    def ancestor_pids(self, pid: int | None = None) -> set[int]:
        """Return `pid` and every ancestor up to PID 1 so VidyaGym never targets its caller."""
        ancestors: set[int] = set()
        cur: int | None = os.getpid() if pid is None else pid
        while cur is not None and cur > 1 and cur not in ancestors:
            ancestors.add(cur)
            nxt = self._ppid_by_pid.get(cur)
            if nxt is None or nxt == cur:
                break
            cur = nxt
        return ancestors

    def matching_game_dir(
        self,
        game_dir: Path,
        *,
        exclude: set[int] = frozenset(),
        exclude_ancestors: bool = True,
    ) -> list[int]:
        """PIDs executing a binary inside `game_dir`, oldest first."""
        casefold = sys.platform in ("win32", "darwin")
        prefixes = _dir_prefixes(game_dir, casefold=casefold)
        if not prefixes:
            return []
        skip = set(exclude)
        if exclude_ancestors:
            skip |= self.ancestor_pids()
        return sorted(
            e.pid
            for e in self.entries
            if e.pid not in skip
            and command_runs_in_dir(e.command, e.exe_path, prefixes, casefold=casefold)
        )


class ProcessControl:
    """Stateless OS process-status and tree-termination primitives."""

    @staticmethod
    def is_running(pid: int) -> bool:
        with suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    @staticmethod
    def is_group_running(pgid: int) -> bool:
        """True if any process in POSIX process group `pgid` is still alive."""
        if sys.platform == "win32":
            return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    @staticmethod
    def process_state(pid: int) -> str | None:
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

    @classmethod
    def is_wedged(cls, pid: int) -> bool:
        """True for uninterruptible states such as macOS `U` and `UEs`."""
        state = cls.process_state(pid)
        return bool(state and state.startswith("U"))

    @classmethod
    def stop_tree(cls, pid: int, adopted: bool, timeout: float) -> bool:
        """Stop `pid` (whole process group/tree unless adopted), escalating to force-kill."""
        if sys.platform == "win32":
            if not adopted:
                with suppress(OSError, subprocess.TimeoutExpired):
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T"],
                        capture_output=True,
                        timeout=5,
                    )
                deadline = time.monotonic() + timeout
                while cls.is_running(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if cls.is_running(pid):
                    with suppress(OSError, subprocess.TimeoutExpired):
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True,
                            timeout=5,
                        )
                return not cls.is_running(pid)
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                return False
            return True

        group = not adopted

        def send(sig: int) -> None:
            os.killpg(pid, sig) if group else os.kill(pid, sig)

        def still_alive() -> bool:
            return (
                (cls.is_running(pid) or cls.is_group_running(pid))
                if group
                else cls.is_running(pid)
            )

        try:
            send(signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return False
        deadline = time.monotonic() + timeout
        while still_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if still_alive():
            with suppress(ProcessLookupError, PermissionError):
                send(signal.SIGKILL)
            kill_deadline = time.monotonic() + min(timeout, 2.0)
            while still_alive() and time.monotonic() < kill_deadline:
                time.sleep(0.02)
        return not still_alive()


__all__ = [
    "ProcessControl",
    "ProcessEntry",
    "ProcessTable",
    "command_runs_in_dir",
    "list_processes",
]
