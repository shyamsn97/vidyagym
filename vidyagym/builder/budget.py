"""Single global deadline & USD budget tracker for `StagedBuildPipeline`.

No per-stage percentage slicing: `--timeout` and `--max-budget-usd` govern the
entire pipeline run, so every step gets whatever wall-clock time and budget remain
instead of getting artificially killed mid-work.
"""

from __future__ import annotations

import time
from typing import Literal

from vidyagym.builder.workflow import StepSpec, evaluate_condition


class BudgetLedger:
    """Tracks one global wall-clock deadline and USD spend cap across the whole pipeline."""

    def __init__(
        self,
        *,
        timeout_s: float | None = None,
        max_budget_usd: float | None = None,
        started_at: float | None = None,
        require_solvable: bool = False,
        audit: bool = True,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_budget_usd = max_budget_usd
        self.started_at = time.monotonic() if started_at is None else started_at
        self.deadline: float | None = (
            None if timeout_s is None else self.started_at + timeout_s
        )
        self.require_solvable = require_solvable
        self.audit = audit

    def remaining_timeout_s(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def remaining_budget_usd(self, spent_usd: float) -> float | None:
        if self.max_budget_usd is None:
            return None
        return max(0.0, self.max_budget_usd - spent_usd)

    def remaining_shares(
        self,
        steps: tuple[StepSpec, ...],
        current_idx: int,
        completed: list[str],
        *,
        attr: Literal["budget_share", "timeout_share"],
        in_repair: bool = False,
    ) -> float:
        """Sum declarative workflow shares (kept for metadata/inspection compatibility)."""
        total = 0.0
        for idx in range(current_idx, len(steps)):
            spec = steps[idx]
            if spec.id in completed:
                continue
            if not evaluate_condition(
                spec.when,
                require_solvable=self.require_solvable,
                audit=self.audit,
            ):
                continue
            if not (in_repair and idx == current_idx):
                total += float(getattr(spec, attr, 0.0))
            if spec.repair and spec.repair.max_attempts > 0:
                total += float(getattr(spec.repair, attr, 0.0))
        return total

    def allocate_budget(
        self,
        share: float = 1.0,
        *,
        spent_usd: float,
        remaining_share_pool: float = 1.0,
    ) -> float | None:
        """Return the full remaining global USD budget (no per-stage slicing)."""
        del share, remaining_share_pool
        if self.max_budget_usd is None:
            return None
        return round(max(0.0, self.max_budget_usd - spent_usd), 2)

    def allocate_timeout(
        self,
        share: float = 1.0,
        *,
        remaining_share_pool: float = 1.0,
        attempts_left: int = 1,
    ) -> float | None:
        """Reserve proportional wall-clock time per phase so `build` cannot starve `verify`."""
        if self.deadline is None:
            return None
        remaining = max(0.0, self.deadline - time.monotonic())
        if remaining <= 0:
            return 1.0
        if remaining_share_pool <= 0 or share <= 0 or share >= remaining_share_pool:
            alloc = remaining / max(1, attempts_left)
        else:
            frac = min(1.0, share / remaining_share_pool)
            alloc = (remaining * frac) / max(1, attempts_left)
            # Keep a sensible minimum so short phases aren't starved, without exceeding remaining.
            alloc = max(min(180.0, remaining), min(remaining, alloc))
        return round(max(1.0, min(remaining, alloc)), 1)

    def allocate_for_invocation(
        self,
        steps: tuple[StepSpec, ...],
        current_idx: int,
        completed: list[str],
        *,
        budget_share: float | None = None,
        timeout_share: float | None = None,
        spent_usd: float = 0.0,
        in_repair: bool = False,
        attempts_left: int = 1,
    ) -> tuple[float | None, float | None]:
        """Global USD rollover + per-phase wall-clock reservation."""
        step = steps[current_idx]
        t_share = timeout_share
        if t_share is None:
            t_share = (
                step.repair.timeout_share
                if in_repair and step.repair is not None
                else step.timeout_share
            )
        t_pool = self.remaining_shares(
            steps,
            current_idx,
            completed,
            attr="timeout_share",
            in_repair=in_repair,
        )
        return (
            self.allocate_budget(spent_usd=spent_usd),
            self.allocate_timeout(
                share=t_share or 0.0,
                remaining_share_pool=t_pool,
                attempts_left=attempts_left if in_repair else 1,
            ),
        )


__all__ = ["BudgetLedger"]
