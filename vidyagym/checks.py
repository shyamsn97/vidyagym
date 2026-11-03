"""Checks and check suites: qualify, task validity, bridge check, package check, doctor, and
runtime check are all `CheckSuite`s, run on one `Checklist` that collects a `Report`."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

from vidyagym.schemas import CheckResult, CheckStatus, Report


class Skip(Exception):
    """The check does not apply (e.g. to a capability the adapter does not claim)."""


class Fail(Exception):
    """The check failed; the message is the whole explanation."""


Check = Callable[[], "str | dict[str, float] | None"]


class Checklist:
    """Checks run in order. A check returns a detail string, a metrics dict, or None; it
    raises `Skip` to skip, and `Fail` or any other exception to fail.

    Checks inside a `stage()` are skipped once an earlier stage has a failure.
    """

    def __init__(self, log: logging.Logger | None = None):
        self.checks: list[CheckResult] = []
        self.log = log
        self.blocked_by: str | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        before = len(self.checks)
        yield
        failed = any(c.status == CheckStatus.FAILED for c in self.checks[before:])
        if failed and self.blocked_by is None:
            self.blocked_by = name

    def run(
        self, name: str, check: Check, *, code: str | None = None, fix: str | None = None
    ) -> bool:
        """Run one check; True unless it failed."""

        if self.blocked_by is not None:
            self.skip(name, f"{self.blocked_by} stage failed")
            return True
        began = time.monotonic()
        try:
            value = check()
        except Skip as exc:
            result = CheckResult(name=name, status=CheckStatus.SKIPPED, detail=str(exc))
        except Fail as exc:
            result = _failed(name, str(exc), code, fix)
        except Exception as exc:
            result = _failed(name, f"{type(exc).__name__}: {exc}", code, fix)
        else:
            result = CheckResult(
                name=name,
                status=CheckStatus.PASSED,
                detail=value if isinstance(value, str) else None,
                metrics=value if isinstance(value, dict) else {},
            )
        self.add(result, time.monotonic() - began)
        return result.status != CheckStatus.FAILED

    def record(
        self,
        name: str,
        ok: bool,
        detail: str | None = None,
        *,
        code: str | None = None,
        fix: str | None = None,
    ) -> bool:
        """Add the outcome of a check computed elsewhere."""

        self.add(
            CheckResult(name=name, status=CheckStatus.PASSED, detail=detail)
            if ok
            else _failed(name, detail, code, fix)
        )
        return ok

    def skip(self, name: str, why: str) -> None:
        self.add(CheckResult(name=name, status=CheckStatus.SKIPPED, detail=why))

    def add(self, result: CheckResult, seconds: float | None = None) -> None:
        self.checks.append(result)
        if self.log is not None:
            took = f" ({seconds:.1f}s)" if seconds is not None else ""
            self.log.info("%s %s%s", result.status.value, result.name, took)

    @property
    def passed(self) -> bool:
        return all(c.status != CheckStatus.FAILED for c in self.checks)

    def report(self, kind: type[Report] = Report, **fields: Any) -> Report:
        return kind(checks=tuple(self.checks), **fields)


@dataclass(frozen=True)
class CheckSpec:
    stage: str
    name: str
    attribute: str
    code: str | None = None
    fix: str | None = None


def check(
    stage: str, *, name: str | None = None, code: str | None = None, fix: str | None = None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a `CheckSuite` method as a check in `stage` (named after the method by default).

    `code` and `fix` are reported when the check fails.
    """

    def mark(method: Callable[..., Any]) -> Callable[..., Any]:
        method.__check__ = CheckSpec(stage, name or method.__name__, method.__name__, code, fix)  # type: ignore[attr-defined]
        return method

    return mark


class CheckSuite:
    """A set of `@check` methods, run in the order they are defined, grouped into stages.

    A stage runs only if every earlier stage passed. Subclasses override `setup`/`teardown`
    for shared resources, `extra_checks` for checks known only at run time, `followed_by` for
    suites that continue on the same checklist, and `report_fields` for the report.
    """

    report_kind: ClassVar[type[Report]] = Report
    log: ClassVar[logging.Logger | None] = None

    @classmethod
    def specs(cls) -> list[CheckSpec]:
        found: dict[str, CheckSpec] = {}
        for klass in reversed(cls.__mro__):
            for attribute, value in vars(klass).items():
                spec = getattr(value, "__check__", None)
                if isinstance(spec, CheckSpec):
                    found[attribute] = spec
        return list(found.values())

    def setup(self) -> None:
        pass

    def teardown(self, checklist: Checklist) -> None:
        pass

    def extra_checks(self) -> list[tuple[str, str, Check]]:
        """`(stage, name, check)` added after the stage's own checks."""

        return []

    def followed_by(self) -> list[CheckSuite]:
        return []

    def report_fields(self) -> dict[str, Any]:
        return {}

    def run(self) -> Report:
        checklist = Checklist(self.log)
        self.run_on(checklist)
        return checklist.report(self.report_kind, **self.report_fields())

    def run_on(self, checklist: Checklist) -> None:
        """Run the checks into an existing checklist (after its earlier stages)."""

        stages: dict[str, list[tuple[CheckSpec, Check]]] = {}
        for spec in self.specs():
            stages.setdefault(spec.stage, []).append((spec, getattr(self, spec.attribute)))
        for stage, name, extra in self.extra_checks():
            stages.setdefault(stage, []).append((CheckSpec(stage, name, name), extra))
        self.setup()
        try:
            for stage, items in stages.items():
                with checklist.stage(stage):
                    for spec, run in items:
                        checklist.run(spec.name, run, code=spec.code, fix=spec.fix)
            for suite in self.followed_by():
                suite.run_on(checklist)
        finally:
            self.teardown(checklist)


def _failed(name: str, detail: str | None, code: str | None, fix: str | None) -> CheckResult:
    return CheckResult(
        name=name, status=CheckStatus.FAILED, detail=detail, code=code, fix=fix or None
    )


def visible_state(state: Any) -> Any:
    """`state` without its text values (labels, messages): what a frame is expected to show
    when it changes."""

    if isinstance(state, dict):
        return {k: visible_state(v) for k, v in state.items() if not isinstance(v, str)}
    return state


def report_json(report: Report) -> dict[str, Any]:
    """The report as JSON, with `ok` (whether nothing failed) first."""

    return {"ok": report.passed, **report.model_dump(mode="json")}


def format_report(report: Report) -> list[str]:
    """One line per check (status, name, metrics, detail), with the fix under a failure."""

    lines = []
    for check in report.checks:
        metrics = ", ".join(f"{k}={v:.3g}" for k, v in check.metrics.items())
        code = f" {check.code}" if check.code else ""
        line = f"{check.status.value.upper():7} {check.name}{code}"
        line += f" ({metrics})" if metrics else ""
        line += f": {check.detail}" if check.detail else ""
        lines.append(line)
        if check.status == CheckStatus.FAILED and check.fix:
            lines.append(f"        fix: {check.fix}")
    return lines
