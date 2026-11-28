"""Durable, Pydantic-typed ownership journal for one agent-driven build run.

Lives at the shared foundation layer alongside `vidyagym.paths` and `vidyagym.integrity` so
`runtime`, `package`, and `builder` can coordinate build-run ownership without violating layer
contracts.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

BUILD_RUN_ENV = "VIDYAGYM_BUILD_RUN_ID"
BUILD_JOURNAL_ENV = "VIDYAGYM_BUILD_RUN_JOURNAL"


class BuildOwnershipError(RuntimeError):
    pass


class OwnershipModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class PreflightRecord(OwnershipModel):
    state: Literal["clean", "failed"]
    at: float
    terminal_state: str | None = None
    error: str | None = None


class LaunchAttemptRecord(OwnershipModel):
    key: str
    method: str
    command: list[str]
    at: float


class LaunchFailureRecord(OwnershipModel):
    key: str | None = None
    method: str
    signature: str
    terminal: str | None = None
    at: float


class PackageBuildRecord(OwnershipModel):
    preflight: PreflightRecord | None = None
    baseline_receipt: dict[str, Any] | None = None
    installs: list[dict[str, Any]] = Field(default_factory=list)
    launch_attempts: list[LaunchAttemptRecord] = Field(default_factory=list)
    launch_failures: list[LaunchFailureRecord] = Field(default_factory=list)
    blocked_terminal: str | None = None


class BuildRunJournal(OwnershipModel):
    schema_version: Literal[1] = Field(1, alias="schema", serialization_alias="schema")
    run_id: str
    workspace: str
    prompt: str | None = None
    harness: str | None = None
    state: Literal["running", "committed", "rolled_back"] = "running"
    created_at: float
    updated_at: float
    finished_at: float | None = None
    reason: str | None = None
    packages: dict[str, PackageBuildRecord] = Field(default_factory=dict)


def active_run_id() -> str | None:
    return os.environ.get(BUILD_RUN_ENV) or None


def journal_path() -> Path | None:
    value = os.environ.get(BUILD_JOURNAL_ENV)
    return Path(value).expanduser().resolve() if value else None


def create_journal(
    workspace: Path,
    *,
    prompt: str | None = None,
    harness: str | None = None,
) -> tuple[str, Path]:
    run_id = uuid.uuid4().hex
    now = time.time()
    path = workspace / ".vidyagym" / "build-runs" / f"{run_id}.json"
    journal = BuildRunJournal(
        run_id=run_id,
        workspace=str(workspace),
        prompt=prompt,
        harness=harness,
        state="running",
        created_at=now,
        updated_at=now,
    )
    _write_journal(path, journal)
    return run_id, path


def load_typed() -> BuildRunJournal | None:
    path = journal_path()
    if path is None or not path.is_file():
        return None
    try:
        return BuildRunJournal.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load() -> dict[str, Any] | None:
    journal = load_typed()
    if journal is None:
        return None
    return journal.model_dump(mode="json", by_alias=True)


def update_typed(mutator: Callable[[BuildRunJournal], None]) -> BuildRunJournal:
    path = journal_path()
    run_id = active_run_id()
    if path is None or run_id is None:
        raise BuildOwnershipError("build ownership environment is incomplete")
    journal = load_typed()
    if journal is None or journal.run_id != run_id:
        raise BuildOwnershipError(f"missing build-run journal for {run_id}")
    mutator(journal)
    journal.updated_at = time.time()
    _write_journal(path, journal)
    return journal


def package_record(journal: BuildRunJournal, adapter_id: str) -> PackageBuildRecord:
    record = journal.packages.get(adapter_id)
    if record is None:
        record = PackageBuildRecord()
        journal.packages[adapter_id] = record
    return record


def begin_install(adapter_id: str, baseline: dict[str, Any] | None) -> None:
    def mutate(journal: BuildRunJournal) -> None:
        package = package_record(journal, adapter_id)
        if not package.installs and package.baseline_receipt is None:
            package.baseline_receipt = baseline

    update_typed(mutate)


def record_install(adapter_id: str, receipt: dict[str, Any]) -> None:
    update_typed(lambda journal: package_record(journal, adapter_id).installs.append(receipt))


def preflight_done(adapter_id: str) -> bool:
    journal = load_typed()
    if journal is None:
        return False
    record = journal.packages.get(adapter_id)
    return bool(record and record.preflight and record.preflight.state == "clean")


def record_preflight(adapter_id: str, state: Literal["clean", "failed"], **details: Any) -> None:
    def mutate(journal: BuildRunJournal) -> None:
        package_record(journal, adapter_id).preflight = PreflightRecord(
            state=state,
            at=time.time(),
            **details,
        )

    update_typed(mutate)


def launch_key(method: str, command: list[str]) -> str:
    """Stable launch configuration, with volatile bridge ports normalized."""

    normalized = [re.sub(r"(?<!\d)\d{4,5}(?!\d)", "<port>", part) for part in command]
    return json.dumps([method, normalized], separators=(",", ":"), sort_keys=True)


def normalize_failure(value: BaseException | str) -> str:
    text = str(value)
    text = re.sub(r"\bpid\s+\d+\b", "pid <pid>", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\d)\d{4,5}(?!\d)", "<port>", text)
    text = re.sub(r"/[^\s:'\"]+", "<path>", text)
    return " ".join(text.lower().split())[:1000]


def require_launch_allowed(adapter_id: str, method: str, command: list[str]) -> str | None:
    if active_run_id() is None:
        return None
    key = launch_key(method, command)

    def mutate(journal: BuildRunJournal) -> None:
        package = package_record(journal, adapter_id)
        if package.blocked_terminal:
            raise BuildOwnershipError(
                f"{adapter_id}: no launch retry after {package.blocked_terminal}; repair or reboot first"
            )
        if any(item.key == key for item in package.launch_failures):
            raise BuildOwnershipError(
                f"{adapter_id}: identical launch retry rejected for build run {journal.run_id}"
            )
        distinct = {item.key for item in package.launch_failures if item.key is not None}
        if len(distinct) >= 2:
            raise BuildOwnershipError(
                f"{adapter_id}: build run already used the initial and one materially "
                "different launch method"
            )
        package.launch_attempts.append(
            LaunchAttemptRecord(key=key, method=method, command=list(command), at=time.time())
        )

    update_typed(mutate)
    return key


def record_launch_failure(
    adapter_id: str,
    method: str,
    key: str | None,
    failure: BaseException | str,
    *,
    terminal: str | None = None,
) -> str:
    signature = normalize_failure(failure)
    if active_run_id() is None:
        return signature

    def mutate(journal: BuildRunJournal) -> None:
        package = package_record(journal, adapter_id)
        package.launch_failures.append(
            LaunchFailureRecord(
                key=key,
                method=method,
                signature=signature,
                terminal=terminal,
                at=time.time(),
            )
        )
        if terminal in {"STOP_FAILED", "REBOOT_REQUIRED"}:
            package.blocked_terminal = terminal

    update_typed(mutate)
    return signature


def mark_finished(state: Literal["committed", "rolled_back"], **details: Any) -> None:
    def mutate(journal: BuildRunJournal) -> None:
        journal.state = state
        journal.finished_at = time.time()
        if "reason" in details:
            journal.reason = details.pop("reason")
        for key, value in details.items():
            setattr(journal, key, value)

    update_typed(mutate)


def _write_journal(path: Path, journal: BuildRunJournal) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = journal.model_dump(mode="json", by_alias=True)
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "BUILD_JOURNAL_ENV",
    "BUILD_RUN_ENV",
    "BuildOwnershipError",
    "BuildRunJournal",
    "LaunchAttemptRecord",
    "LaunchFailureRecord",
    "PackageBuildRecord",
    "PreflightRecord",
    "active_run_id",
    "begin_install",
    "create_journal",
    "journal_path",
    "launch_key",
    "load",
    "load_typed",
    "mark_finished",
    "normalize_failure",
    "package_record",
    "preflight_done",
    "record_install",
    "record_launch_failure",
    "require_launch_allowed",
    "record_preflight",
    "update_typed",
]
