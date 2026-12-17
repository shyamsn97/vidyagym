"""Unified run-evidence store (`<package>/evidence/runs/` and `index.jsonl`).

Single source of truth for reading, verifying, and selecting recorded agent runs across
`vidyagym session`, `vidyagym qualify`, `vidyagym forensics`, and `vidyagym package check`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from vidyagym.gym.traces.verify import verify_trace
from vidyagym.integrity import sha256_file

RUN_LOG = "index.jsonl"
RECORDERS = ("vidyagym session", "vidyagym play")
EXECUTION_ONLY_OPTIONS = frozenset({"speed", "fps", "timing"})


def normalize_run_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Strip execution-speed knobs (`speed`, `fps`, `timing`) while keeping task options strict."""
    if not options:
        return {}
    return {k: v for k, v in options.items() if k not in EXECUTION_ONLY_OPTIONS}


@dataclass(frozen=True)
class RunEntry:
    """One ledger row in `evidence/runs/index.jsonl`."""

    file: str
    environment: str
    sha256: str
    code: str | None = None
    options: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoadedRun:
    """A recorded run loaded from disk and verified against its ledger SHA-256."""

    file: str
    environment: str
    code: str | None = None
    payload: dict[str, Any] | None = None
    problem: str | None = None
    older_code: bool = False

    @property
    def is_valid_file(self) -> bool:
        return self.problem is None and self.payload is not None

    @property
    def success(self) -> bool:
        return bool(self.payload and self.payload.get("success"))

    @property
    def recorded_by(self) -> str:
        return str((self.payload or {}).get("recorded_by", ""))

    @property
    def trace(self) -> Any:
        return (self.payload or {}).get("trace")

    @property
    def total_return(self) -> float:
        if not self.payload:
            return 0.0
        return float(sum(self.payload.get("rewards", ())))

    def to_record(self) -> dict[str, Any]:
        """Legacy dict representation consumed by `TaskValidity` and `load_runs`."""
        if self.problem is not None:
            out: dict[str, Any] = {"file": self.file, "problem": self.problem}
        else:
            out = {**(self.payload or {}), "file": self.file}
        if self.older_code:
            out["older_code"] = True
        return out


@dataclass(frozen=True)
class RunSelection:
    """Runs selected for qualification against a specific package `code_version`.

    Core invariant:
      - If any runs exist for `current_code`, `active` contains ONLY those current-code
        runs (strict integrity enforced; superseded historical runs are ignored so editing
        a task in place and recording a new win never conflicts with old recordings).
      - Only when zero current-code runs exist does `active` fall back to `older_code`
        runs (for deterministic replay or a clear "recorded on older code" message).
    """

    active: tuple[LoadedRun, ...]
    superseded: tuple[LoadedRun, ...] = ()
    using_older_fallback: bool = False
    skipped_options: int = 0

    def active_records(self) -> list[dict[str, Any]]:
        return [run.to_record() for run in self.active]


class RunStore:
    """Single owner of an `evidence/runs/` directory and its `index.jsonl` ledger."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    @property
    def index_path(self) -> Path:
        return self.directory / RUN_LOG

    def append(
        self,
        path: Path,
        *,
        environment: str | None,
        code: str | None,
        options: dict[str, Any] | None = None,
    ) -> RunEntry:
        """Hash `path` and append an immutable ledger entry to `index.jsonl`."""
        self.directory.mkdir(parents=True, exist_ok=True)
        digest = sha256_file(path)
        raw = {
            "file": path.name,
            "environment": environment,
            "code": code,
            "options": options or {},
            "sha256": digest,
        }
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(raw) + "\n")
        return RunEntry(
            file=path.name,
            environment=str(environment or ""),
            sha256=digest,
            code=code,
            options=options or {},
            raw=raw,
        )

    def entries(self, environment: str | None = None) -> list[RunEntry]:
        """Read deduplicated ledger entries (last row per filename wins, preserving order)."""
        if not self.index_path.is_file():
            return []
        logged: dict[str, RunEntry] = {}
        for raw_line in self.index_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            env = item.get("environment")
            if environment is not None and env != environment:
                continue
            name = item["file"]
            logged[name] = RunEntry(
                file=name,
                environment=str(env or ""),
                sha256=str(item.get("sha256", "")),
                code=item.get("code"),
                options=item.get("options", {}) or {},
                raw=item,
            )
        return list(logged.values())

    def verify_integrity(self) -> list[str]:
        """Verify every row in `index.jsonl` parses cleanly and matches its file SHA-256."""
        if not self.index_path.is_file():
            return []
        problems: list[str] = []
        text = self.index_path.read_text(encoding="utf-8", errors="replace")
        for lineno, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except ValueError as exc:
                problems.append(f"evidence/runs/index.jsonl:{lineno}: invalid JSON ({exc})")
                continue
            filename = entry.get("file")
            expected_sha = entry.get("sha256")
            if not isinstance(filename, str) or not isinstance(expected_sha, str):
                problems.append(f"evidence/runs/index.jsonl:{lineno}: missing file or sha256")
                continue
            target = self.directory / filename
            if not target.is_file():
                problems.append(
                    f"evidence/runs/{filename}: missing file referenced by index.jsonl"
                )
                continue
            if sha256_file(target) != expected_sha:
                problems.append(
                    f"evidence/runs/{filename}: sha256 mismatch against index.jsonl"
                )
        return problems

    def load(
        self,
        environment: str,
        *,
        code: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[list[LoadedRun], int]:
        """Load recordings for `environment`, returning `(runs, skipped_outdated_count)`."""
        selected: list[RunEntry] = []
        skipped = 0
        want_options = normalize_run_options(options) if options is not None else None
        for entry in self.entries(environment):
            if (code is not None and entry.code != code) or (
                want_options is not None and normalize_run_options(entry.options) != want_options
            ):
                skipped += 1
                continue
            selected.append(entry)

        loaded: list[LoadedRun] = []
        for entry in selected:
            file = self.directory / entry.file
            if not file.is_file():
                loaded.append(
                    LoadedRun(
                        file=entry.file,
                        environment=entry.environment,
                        code=entry.code,
                        problem="is missing",
                    )
                )
            elif sha256_file(file) != entry.sha256:
                loaded.append(
                    LoadedRun(
                        file=entry.file,
                        environment=entry.environment,
                        code=entry.code,
                        problem="was changed after it was recorded",
                    )
                )
            else:
                payload = json.loads(file.read_text(encoding="utf-8"))
                loaded.append(
                    LoadedRun(
                        file=entry.file,
                        environment=entry.environment,
                        code=entry.code or payload.get("code"),
                        payload=payload,
                    )
                )
        return loaded, skipped

    def select_for_qualification(
        self,
        environment: str,
        *,
        current_code: str | None,
        options: dict[str, Any] | None = None,
    ) -> RunSelection:
        """Select runs to judge during `qualify` (current-code-first, older-code fallback)."""
        all_runs, skipped_options = self.load(environment, code=None, options=options)
        if not current_code:
            return RunSelection(active=tuple(all_runs), skipped_options=skipped_options)

        current: list[LoadedRun] = []
        older: list[LoadedRun] = []
        for run in all_runs:
            if run.code and run.code != current_code:
                older.append(replace(run, older_code=True))
            else:
                current.append(run)

        if current:
            return RunSelection(
                active=tuple(current),
                superseded=tuple(older),
                using_older_fallback=False,
                skipped_options=skipped_options,
            )
        return RunSelection(
            active=tuple(older),
            superseded=(),
            using_older_fallback=bool(older),
            skipped_options=skipped_options,
        )

    def has_verified_win(
        self,
        environment: str,
        *,
        current_code: str | None,
        task_factory: Callable[[], Any],
        observation_space: Any,
        options: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Check whether `evidence/runs/` holds at least one trace-verified winning run on current code."""
        selection = self.select_for_qualification(
            environment, current_code=current_code, options=options
        )
        if not selection.active:
            return False, f"no recorded runs for {environment} in {self.directory}"
        if selection.using_older_fallback:
            return (
                False,
                f"only older-code recordings found for {environment}; record a new win on current code",
            )

        wins = 0
        problems: list[str] = []
        for run in selection.active:
            if run.problem is not None:
                problems.append(f"{run.file}: {run.problem}")
                continue
            if not run.recorded_by.startswith(RECORDERS):
                problems.append(f"{run.file}: not recorded by vidyagym session/play")
                continue
            if not run.trace:
                problems.append(f"{run.file}: missing timed trace")
                continue
            report = verify_trace(
                run.trace,
                name=run.file,
                task=task_factory,
                observation_space=observation_space,
            )
            if not report.passed:
                failed = report.failed()
                detail = f"{failed[0].name}: {failed[0].detail}" if failed else "trace verify failed"
                problems.append(f"{run.file}: {detail}")
                continue
            if run.success:
                wins += 1

        if wins > 0:
            return True, f"{wins} verified winning run(s) for {environment}"
        if problems:
            return False, "; ".join(problems[:3])
        return False, f"none of {len(selection.active)} recorded run(s) for {environment} succeeded"


__all__ = [
    "EXECUTION_ONLY_OPTIONS",
    "LoadedRun",
    "RECORDERS",
    "RUN_LOG",
    "RunEntry",
    "RunSelection",
    "RunStore",
    "normalize_run_options",
]
