"""Versioned public models shared by adapters, bridges, and qualification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CORE_PROTOCOL_VERSION = "3"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FileFingerprint(StrictModel):
    """A content identity with a logical, never host-absolute, path."""

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)


class GameFingerprint(StrictModel):
    """Deterministic identity signals available from an installed game."""

    schema_version: int = 1
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    platform: str
    steam_app: int | None = None
    steam_build_id: str | None = None
    executable: FileFingerprint | None = None
    managed_assemblies: tuple[FileFingerprint, ...] = ()


class SourceFingerprint(StrictModel):
    """Path-independent identity of the inputs used to build an adapter."""

    schema_version: int = 1
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    files: tuple[FileFingerprint, ...]
    vidyagym_version: str
    vendor_version: str
    vendor_revision: str


class ArtifactFingerprint(FileFingerprint):
    """Identity of one built bridge/install artifact."""


class Compatibility(StrictModel):
    """Compatibility evidence declared by a package.

    Old manifests omit this field and therefore remain explicitly unverified.
    """

    status: Literal["unverified", "verified"] = "unverified"
    games: tuple[GameFingerprint, ...] = ()
    sources: tuple[SourceFingerprint, ...] = ()
    artifacts: tuple[ArtifactFingerprint, ...] = ()


class CapabilitySet(StrictModel):
    """What an adapter or bridge claims; qualification gates checks on these claims."""

    reset: str = "unknown"
    events_lossless: bool = False
    deterministic: bool = False
    snapshot: bool = False
    headless: bool = False
    ready: bool = False
    """Observations say whether the game accepts input now (needed by `until: ready`)."""
    frame_times: bool = False
    """Observations carry the game's own frame interval (`frame_interval_ms`)."""
    seeded_reset: bool = False
    """Same-seed resets rebuild the same world (checked by `reset_fingerprint`)."""
    lockstep: bool = False
    """Bridge freezes the game between steps and advances `ticks_per_step` per `step()`."""
    timescale: bool = False
    """Bridge supports configurable training speedup via `reset(options={'speed': float})`."""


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
    observe_rpc_duration: float | None = None
    capture_duration: float | None = None
    """Optional host-side portions of observe, in seconds (capture includes resizing)."""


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
    reward_terms: dict[str, Any] = field(default_factory=dict)
    terminated: bool | dict[str, bool] = False
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    # Fraction of the way to success in [0, 1], separate from the reward; 1.0 iff success.
    progress: float | dict[str, float] | None = None
    success: bool | dict[str, bool] = False
    done: bool | None = None

    @property
    def is_done(self) -> bool:
        if self.done is not None:
            return bool(self.done)
        if isinstance(self.terminated, dict):
            if "__all__" in self.terminated:
                return bool(self.terminated["__all__"])
            return bool(self.terminated) and all(self.terminated.values())
        return bool(self.terminated)

    def rewards(self, agents: tuple[str, ...]) -> dict[str, float]:
        if any(isinstance(v, dict) for v in self.reward_terms.values()):
            return {
                aid: float(sum(float(x) for x in (self.reward_terms.get(aid) or {}).values()))
                for aid in agents
            }
        scalar = float(sum(float(x) for x in self.reward_terms.values()))
        return {aid: scalar for aid in agents}

    def terminated_map(self, agents: tuple[str, ...]) -> dict[str, bool]:
        if isinstance(self.terminated, dict):
            out = {aid: bool(self.terminated.get(aid, self.is_done)) for aid in agents}
        else:
            out = {aid: bool(self.terminated) for aid in agents}
        out["__all__"] = self.is_done
        return out

    def success_map(self, agents: tuple[str, ...]) -> dict[str, bool]:
        if isinstance(self.success, dict):
            return {aid: bool(self.success.get(aid, False)) for aid in agents}
        return {aid: bool(self.success) for aid in agents}

    @property
    def reward(self) -> float:
        if any(isinstance(v, dict) for v in self.reward_terms.values()):
            first = next(iter(self.reward_terms.values()), {})
            return float(sum(float(x) for x in first.values()))
        return float(sum(float(x) for x in self.reward_terms.values()))


class CheckStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    WARNED = "warned"


class CheckTier(StrEnum):
    REQUIRED = "required"
    CLAIMED = "claimed"
    ADVISORY = "advisory"


class CheckResult(StrictModel):
    name: str
    status: CheckStatus
    tier: CheckTier | None = None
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

    def warned(self) -> list[CheckResult]:
        return [check for check in self.checks if check.status == CheckStatus.WARNED]


class QualificationIdentity(StrictModel):
    """Exact source, artifact, game, and protocol tuple bound to a qualification report."""

    schema_version: int = 2
    vidyagym_version: str
    protocol_version: str = CORE_PROTOCOL_VERSION
    install_id: str | None = None
    generation: int | None = None
    source_fingerprint: SourceFingerprint | None = None
    game_fingerprint: GameFingerprint | None = None
    artifacts: tuple[ArtifactFingerprint, ...] = ()


class QualificationReport(Report):
    adapter_id: str
    task: str | None = None
    profile: dict[str, Any] = Field(default_factory=dict)
    teacher_attempts: list[dict[str, Any]] = Field(default_factory=list)
    recording: dict[str, Any] | None = None
    """Selected scored attempt, with paths relative to the task's forensics directory."""
    vidyagym_version: str | None = None
    qualification_schema_version: int = 2
    identity: QualificationIdentity | None = None
    capabilities: CapabilitySet | None = None
    timing_profile: dict[str, Any] | None = None
    """The timing used and its measured p50/p99 per measurement (and per action kind), from
    the timing checks; rendered into EVIDENCE.md."""
    measurements: dict[str, Any] = Field(default_factory=dict)
    """Non-gating numbers collected during qualification (do-nothing return, random wins,
    observe p99, steps/s, seeded resets)."""
