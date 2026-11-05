"""Versioned public models shared by adapters, bridges, and qualification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

CORE_PROTOCOL_VERSION = "3"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PixelSync(StrEnum):
    SYNCED = "synced"
    WINDOW = "window"
    NONE = "none"


class CapabilitySet(StrictModel):
    """What an adapter or bridge claims; qualification gates checks on these claims."""

    reset: str = "unknown"
    events_lossless: bool = False
    pixels: PixelSync = PixelSync.NONE
    deterministic: bool = False
    snapshot: bool = False
    headless: bool = False
    ready: bool = False
    """Observations say whether the game accepts input now (needed by `until: ready`)."""
    frame_times: bool = False
    """Observations carry the frame's age and the game's frame interval."""


class GameEvent(StrictModel):
    seq: int = Field(ge=0)
    epoch: int | None = Field(default=None, ge=0)
    t: float | None = None
    """Host time of the event: absolute in an `Observed`, seconds since reset in a
    `Transition`."""
    tick: int | None = Field(default=None, ge=0)
    """The game's own counter, if the bridge reads it; logged, never relied on."""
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
    timing: dict[str, Any] = Field(default_factory=dict)
    """`Timing` fields the game needs (the manifest's `timing:`), over the defaults."""
    actions: dict[str, Any] = Field(default_factory=dict)
    """How continuous actions are discretized (the manifest's `actions:`), over the defaults."""


class AdapterConfig(StrictModel):
    game: str
    task: str
    render_mode: str | None = None
    timing: dict[str, Any] = Field(default_factory=dict)
    """The resolved `Timing` as a dict (empty: the defaults)."""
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
class Observed:
    """The newest game state an adapter has, read without waiting for a new frame.

    Times are host `time.perf_counter()` seconds; unknown evidence is `None`, never invented.
    """

    observation: Any
    t: float
    """When the state was read (for a bridge, the middle of the request's round trip)."""
    events: tuple[GameEvent, ...] = ()
    """Every event since the previous observation, in order, with absolute host times."""
    epoch: int | None = None
    action_seq: int | None = None
    """The latest action the game has applied."""
    ready: bool | None = None
    frame_age: float | None = None
    """How old the frame was at `t`."""
    frame_interval: float | None = None
    """Time between the game's frames, 1 / its frame rate."""
    frames: int | None = None
    """The game's running count of rendered frames, if known."""
    tick: int | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Transition:
    """What happened in one step. Times are seconds since reset; unknown evidence is `None`."""

    observation: Any
    events: tuple[GameEvent, ...] = ()
    epoch: int | None = None
    t_start: float | None = None
    """When the previous observation was read."""
    t_end: float | None = None
    """When this observation was read."""
    action_seq: int | None = None
    action: Any = None
    """The action the game held during the step."""
    tick: int | None = None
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


class CheckStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class CheckResult(StrictModel):
    name: str
    status: CheckStatus
    detail: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    code: str | None = None
    """Stable error code (e.g. `E_NOT_INSTALLED`) when the failure has one."""
    fix: str | None = None
    """What to do about a failure."""


class Report(StrictModel):
    """The outcome of a set of checks: qualify, bridge check, package check, doctor, runtime."""

    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check.status != CheckStatus.FAILED for check in self.checks)

    def failed(self) -> list[CheckResult]:
        return [check for check in self.checks if check.status == CheckStatus.FAILED]


class QualificationReport(Report):
    adapter_id: str
    task: str | None = None
    vidyagym_version: str | None = None
    capabilities: CapabilitySet | None = None
    timing_profile: dict[str, Any] | None = None
    """The timing used and its measured p50/p99 per measurement (and per action kind), from
    the timing checks; rendered into EVIDENCE.md."""
