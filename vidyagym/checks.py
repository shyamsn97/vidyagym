"""Checks and check suites: qualify, task validity, bridge check, package check, doctor, and
runtime check are all `CheckSuite`s, run on one `Checklist` that collects a `Report`."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

from vidyagym.schemas import CheckResult, CheckStatus, CheckTier, Report


class Skip(Exception):
    """The check does not apply (e.g. to a capability the adapter does not claim)."""


class Warn(Exception):
    """Advisory warning; reported as WARN and never blocks qualification."""


class Fail(Exception):
    """The check failed; the message is the whole explanation."""


Check = Callable[[], "str | dict[str, float] | None"]


class Checklist:
    """Checks run in order. A check returns a detail string, a metrics dict, or None; it
    raises `Skip` to skip, `Warn` to warn, and `Fail` or any other exception to fail (or warn
    when the check's tier is `ADVISORY`).

    Checks inside a `stage()` are skipped once an earlier stage has a failure.
    """

    def __init__(self, log: logging.Logger | None = None, *, only: set[str] | None = None):
        self.checks: list[CheckResult] = []
        self.log = log
        self.only = set(only) if only is not None else None
        self.blocked_by: str | None = None
        self._current_stage: str | None = None
        self._current_stage_fail_fast: bool = False

    @contextmanager
    def stage(self, name: str, *, fail_fast: bool = False) -> Iterator[None]:
        before = len(self.checks)
        previous_stage = self._current_stage
        previous_ff = self._current_stage_fail_fast
        self._current_stage = name
        self._current_stage_fail_fast = fail_fast
        try:
            yield
        finally:
            self._current_stage = previous_stage
            self._current_stage_fail_fast = previous_ff
        failed = any(c.status == CheckStatus.FAILED for c in self.checks[before:])
        if failed and self.blocked_by is None:
            self.blocked_by = name

    def run(
        self,
        name: str,
        check: Check,
        *,
        code: str | None = None,
        fix: str | None = None,
        tier: CheckTier | None = None,
    ) -> bool:
        """Run one check; True unless it failed."""

        if self.only is not None and name not in self.only:
            return True
        if self.blocked_by is not None:
            self.skip(name, f"{self.blocked_by} stage failed", tier=tier)
            return True
        began = time.monotonic()
        try:
            value = check()
        except Skip as exc:
            result = CheckResult(name=name, status=CheckStatus.SKIPPED, tier=tier, detail=str(exc))
        except Warn as exc:
            result = CheckResult(name=name, status=CheckStatus.WARNED, tier=tier, detail=str(exc))
        except Fail as exc:
            if tier == CheckTier.ADVISORY:
                result = CheckResult(
                    name=name, status=CheckStatus.WARNED, tier=tier, detail=str(exc)
                )
            else:
                result = _failed(name, str(exc), code, fix, tier=tier)
        except Exception as exc:
            if tier == CheckTier.ADVISORY and isinstance(exc, AssertionError):
                result = CheckResult(
                    name=name, status=CheckStatus.WARNED, tier=tier, detail=str(exc)
                )
            else:
                result = _failed(name, f"{type(exc).__name__}: {exc}", code, fix, tier=tier)
        else:
            result = CheckResult(
                name=name,
                status=CheckStatus.PASSED,
                tier=tier,
                detail=value if isinstance(value, str) else None,
                metrics=value if isinstance(value, dict) else {},
            )
        self.add(result, time.monotonic() - began)
        if (
            self._current_stage_fail_fast
            and result.status == CheckStatus.FAILED
            and tier == CheckTier.REQUIRED
            and self._current_stage is not None
            and self.blocked_by is None
        ):
            self.blocked_by = self._current_stage
        return result.status != CheckStatus.FAILED

    def record(
        self,
        name: str,
        ok: bool,
        detail: str | None = None,
        *,
        code: str | None = None,
        fix: str | None = None,
        tier: CheckTier | None = None,
    ) -> bool:
        """Add the outcome of a check computed elsewhere."""

        self.add(
            CheckResult(name=name, status=CheckStatus.PASSED, tier=tier, detail=detail)
            if ok
            else _failed(name, detail, code, fix, tier=tier)
        )
        return ok

    def skip(self, name: str, why: str, *, tier: CheckTier | None = None) -> None:
        self.add(CheckResult(name=name, status=CheckStatus.SKIPPED, tier=tier, detail=why))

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
    tier: CheckTier | None = None


def check(
    stage: str,
    *,
    name: str | None = None,
    code: str | None = None,
    fix: str | None = None,
    tier: CheckTier | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a `CheckSuite` method as a check in `stage` (named after the method by default).

    `code` and `fix` are reported when the check fails. `tier` classifies qualification checks
    into REQUIRED, CLAIMED, or ADVISORY (advisory checks warn instead of failing).
    """

    def mark(method: Callable[..., Any]) -> Callable[..., Any]:
        method.__check__ = CheckSpec(
            stage, name or method.__name__, method.__name__, code, fix, tier
        )  # type: ignore[attr-defined]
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
    fail_fast_stages: ClassVar[frozenset[str]] = frozenset()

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

    def run(self, *, only: set[str] | None = None) -> Report:
        checklist = Checklist(self.log, only=only)
        self.run_on(checklist)
        return checklist.report(self.report_kind, **self.report_fields())

    def all_check_names(self) -> set[str]:
        names = {spec.name for spec in self.specs()}
        names.update(name for _, name, _ in self.extra_checks())
        for suite in self.followed_by():
            names.update(suite.all_check_names())
        return names

    def check_tier(self, spec: CheckSpec) -> CheckTier | None:
        return spec.tier

    def run_on(self, checklist: Checklist) -> None:
        """Run the checks into an existing checklist (after its earlier stages)."""

        stages: dict[str, list[tuple[CheckSpec, Check]]] = {}
        for spec in self.specs():
            stages.setdefault(spec.stage, []).append((spec, getattr(self, spec.attribute)))
        for stage, name, extra in self.extra_checks():
            stages.setdefault(stage, []).append(
                (CheckSpec(stage, name, name, tier=CheckTier.CLAIMED), extra)
            )
        self.setup()
        try:
            for stage, items in stages.items():
                with checklist.stage(stage, fail_fast=stage in self.fail_fast_stages):
                    for spec, run in items:
                        checklist.run(
                            spec.name,
                            run,
                            code=spec.code,
                            fix=spec.fix,
                            tier=self.check_tier(spec),
                        )
            for suite in self.followed_by():
                suite.run_on(checklist)
        finally:
            self.teardown(checklist)


def _failed(
    name: str,
    detail: str | None,
    code: str | None,
    fix: str | None,
    *,
    tier: CheckTier | None = None,
) -> CheckResult:
    return CheckResult(
        name=name, status=CheckStatus.FAILED, tier=tier, detail=detail, code=code, fix=fix or None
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


_STATUS_LABEL = {
    CheckStatus.PASSED: "PASSED",
    CheckStatus.FAILED: "FAILED",
    CheckStatus.SKIPPED: "SKIPPED",
    CheckStatus.WARNED: "WARN",
}


def _format_check_lines(check: CheckResult) -> list[str]:
    metrics = ", ".join(f"{k}={v:.3g}" for k, v in check.metrics.items())
    code = f" {check.code}" if check.code else ""
    label = _STATUS_LABEL.get(check.status, check.status.value.upper())
    line = f"{label:7} {check.name}{code}"
    line += f" ({metrics})" if metrics else ""
    line += f": {check.detail}" if check.detail else ""
    lines = [line]
    if check.status == CheckStatus.FAILED and check.fix:
        lines.append(f"        fix: {check.fix}")
    return lines


def _format_probe(row: dict[str, Any]) -> list[str]:
    def number(key: str, suffix: str = "") -> str:
        value = row.get(key)
        if isinstance(value, int):
            return f"{value}{suffix}"
        return f"{value:.4g}{suffix}" if value is not None else "n/a"

    status = row.get("status", "baseline")
    setting = "requested_speed" if "requested_speed" in row else "speed"
    heading = f"requested {number(setting, 'x')} ({status})"
    if status == "unsupported_speed":
        return [f"{heading} | measured n/a: {row.get('detail', 'no sample')}"]
    lines = [
        f"{heading} | measured {number('sim_per_wall')} game s/wall s"
        f" | gain vs measured 1x {number('baseline_gain', 'x')} | {number('wall_sps')} steps/s"
    ]
    if row.get("wall_speedup") is not None:
        lines[0] += f" ({number('wall_speedup', 'x')} steps/s vs 1x)"
    inputs = row.get("input_source") or "n/a"
    if status != "baseline":
        match = row.get("actions_match")
        inputs += {
            True: ", actions match 1x", False: ", workload mismatch", None: ", action match n/a",
        }[match]
    frames = number("distinct_frames")
    if "frames_observed" in row:
        frames = f"{frames}/{row['frames_observed']}" if row["frames_observed"] else "n/a"
    lines.append(
        f"  {number('steps')} steps | Δtick {number('tick_delta')} | Δsim {number('sim_t_delta', ' s')}"
        f" | distinct frames {frames} (incl. reset) | inputs: {inputs}"
    )
    costs = row.get("cost_ms") or {}
    if costs:
        lines.append("  p50/p99 ms (overlapping): " + ", ".join(
            f"{name} {cost['p50']:.2f}/{cost['p99']:.2f}"
            for name, cost in sorted(costs.items(), key=lambda item: -item[1]["p50"])
        ))
    else:
        lines.append("  costs: n/a")
    if status == "parity_diverged" and row.get("detail"):
        lines.append(f"  {row['detail']}")
    if "endpoint_differences" in row:
        gaps = row["endpoint_differences"]
        detail = ", ".join(
            f"[{d['index']}] {d['baseline']:.4g} → {d['value']:.4g} (Δ {d['abs_diff']:.4g})"
            for d in gaps or ()
        )
        lines.append("  largest endpoint differences vs 1x: " + (detail or ("n/a" if gaps is None else "none")))
    return lines


def _format_measurements(measurements: dict[str, Any]) -> str:
    parts: list[str] = []
    probes: list[str] = []
    baseline = measurements.get("parity_baseline")
    if baseline:
        probes.extend(_format_probe(baseline))
    for key, value in measurements.items():
        if value is None:
            continue
        if baseline and key in {
            "parity_baseline", "baseline_sps", "baseline_cost_ms", "baseline_sim_per_wall",
            "parity_effective_speedup",
        }:
            continue
        if key == "parity_ladder":
            for row in value:
                probes.extend(_format_probe(row))
        elif key == "baseline_cost_ms":
            parts.append("1x p50 ms: " + ", ".join(
                f"{label} {cost['p50']:.2f}" for label, cost in value.items()
            ))
        elif isinstance(value, bool):
            parts.append(f"{key} {'yes' if value else 'no'}")
        elif isinstance(value, float):
            parts.append(f"{key} {value:.3g}")
        else:
            parts.append(f"{key} {value}")
    return "\n".join(filter(None, [" | ".join(parts), *probes]))


def format_report(report: Report) -> list[str]:
    """One line per check (status, name, metrics, detail), with the fix under a failure.

    When checks carry a tier (qualification), groups them under REQUIRED / CLAIMED / ADVISORY
    followed by MEASURED if the report carries measurements.
    """

    tiered = any(c.tier is not None for c in report.checks)
    lines: list[str] = []
    if tiered:
        for tier in (CheckTier.REQUIRED, CheckTier.CLAIMED, CheckTier.ADVISORY):
            group = [
                c
                for c in report.checks
                if c.tier == tier
                and not (tier == CheckTier.CLAIMED and c.status == CheckStatus.SKIPPED)
            ]
            if not group:
                continue
            lines.append(tier.value.upper())
            for item in group:
                lines.extend(_format_check_lines(item))
        untyped = [c for c in report.checks if c.tier is None]
        for item in untyped:
            lines.extend(_format_check_lines(item))
    else:
        for item in report.checks:
            lines.extend(_format_check_lines(item))
    measurements = getattr(report, "measurements", None)
    if isinstance(measurements, dict) and measurements:
        summary = _format_measurements(measurements)
        if summary:
            lines.append("MEASURED")
            lines.extend(f"        {line}" for line in summary.splitlines())
    return lines
