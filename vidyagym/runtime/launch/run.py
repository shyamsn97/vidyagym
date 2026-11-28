"""Persisted state for one game launch and its matching stop transaction."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

PREPARING = "PREPARING"
RUNNING = "RUNNING"
STOPPING = "STOPPING"
CLEAN = "CLEAN"
STOP_FAILED = "STOP_FAILED"
REBOOT_REQUIRED = "REBOOT_REQUIRED"
RESTORE_FAILED = "RESTORE_FAILED"

TERMINAL_STATES = {CLEAN, STOP_FAILED, REBOOT_REQUIRED, RESTORE_FAILED}


class RunTransaction:
    """An atomically updated launch record that survives the launching process."""

    def __init__(self, path: Path, state: dict[str, Any]):
        self.path = path
        self.state = state

    @classmethod
    def create(
        cls,
        path: Path,
        *,
        adapter_id: str,
        port: int,
        method: str,
        command: list[str],
        log: Path,
        build_run_id: str | None = None,
        build_launch_key: str | None = None,
    ) -> RunTransaction:
        now = time.time()
        run = cls(
            path,
            {
                "run_id": uuid.uuid4().hex,
                "adapter_id": adapter_id,
                "port": port,
                "state": PREPARING,
                "method": method,
                "command": command,
                "log": str(log),
                "build_run_id": build_run_id,
                "build_launch_key": build_launch_key,
                "pid": None,
                "process_group": False,
                "adopted": False,
                "process_state": None,
                "guard_path": None,
                "guard_report": None,
                "created_at": now,
                "updated_at": now,
            },
        )
        run.save()
        return run

    @classmethod
    def load(cls, path: Path) -> RunTransaction | None:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return cls(path, state) if isinstance(state, dict) else None

    def update(self, state: str | None = None, **fields: Any) -> None:
        if state is not None:
            self.state["state"] = state
        self.state.update(fields)
        self.state["updated_at"] = time.time()
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                json.dumps(self.state, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)


__all__ = [
    "CLEAN",
    "PREPARING",
    "REBOOT_REQUIRED",
    "RESTORE_FAILED",
    "RUNNING",
    "RunTransaction",
    "STOP_FAILED",
    "STOPPING",
    "TERMINAL_STATES",
]
