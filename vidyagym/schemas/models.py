"""Versioned public models shared by adapters, bridges, and qualification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

CORE_PROTOCOL_VERSION = "2"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClockMode(StrEnum):
    EXACT_TICK = "exact_tick"
    PAUSE_POLL = "pause_poll"
    REALTIME = "realtime"


class PixelSync(StrEnum):
    SYNCED = "synced"
    WINDOW = "window"
    NONE = "none"


class CapabilitySet(StrictModel):
    """What an adapter or bridge claims; qualification gates checks on these claims."""

    clock: ClockMode = ClockMode.REALTIME
    exact_action_ticks: bool = False
    reset: str = "unknown"
    events_lossless: bool = False
    pixels: PixelSync = PixelSync.NONE
    deterministic: bool = False
    snapshot: bool = False
    headless: bool = False
    faster_than_realtime: float | None = Field(default=None, gt=0)


class GameEvent(StrictModel):
    seq: int = Field(ge=0)
    epoch: int | None = Field(default=None, ge=0)
    tick: int | None = Field(default=None, ge=0)
    kind: str = Field(min_length=1)
    actor: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AdapterDescriptor(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    version: str = "0.0.0"
    protocol_version: str = CORE_PROTOCOL_VERSION
    display_name: str
    tasks: dict[str, str] = Field(min_length=1)
    capabilities: CapabilitySet = Field(default_factory=CapabilitySet)


class AdapterConfig(StrictModel):
    game: str
    task: str
    ticks_per_step: int = Field(default=1, gt=0)
    render_mode: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class ResetResult:
    """The initial state produced by `GameAdapter.reset()`."""

    observation: Any
    info: dict[str, Any] = field(default_factory=dict)
    epoch: int | None = None
    tick: int | None = None
    fingerprint: str | None = None


@dataclass(frozen=True)
class Transition:
    """One completed action. Unknown evidence is `None`, never invented."""

    observation: Any
    events: tuple[GameEvent, ...] = ()
    epoch: int | None = None
    tick_start: int | None = None
    tick_end: int | None = None
    action_seq: int | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskResult:
    reward_terms: dict[str, float] = field(default_factory=dict)
    terminated: bool = False
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    # Fraction of the way to success in [0, 1], separate from the reward; 1.0 iff success.
    progress: float | None = None
    success: bool = False

    @property
    def reward(self) -> float:
        return float(sum(self.reward_terms.values()))


class QualificationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class QualificationCheck(StrictModel):
    name: str
    status: QualificationStatus
    detail: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class QualificationReport(StrictModel):
    adapter_id: str
    task: str | None = None
    vidyagym_version: str | None = None
    capabilities: CapabilitySet | None = None
    checks: tuple[QualificationCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.status != QualificationStatus.FAILED for check in self.checks)
