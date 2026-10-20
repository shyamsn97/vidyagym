"""Versioned public models shared by adapter plugins, bundles, and qualification."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

CORE_PROTOCOL_VERSION = "1"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClockMode(StrEnum):
    EXACT_TICK_BARRIER = "exact_tick_barrier"
    PAUSE_POLL = "pause_poll"
    REALTIME = "realtime"


class Visibility(StrEnum):
    HUMAN = "human"
    STRUCTURED_VISIBLE = "structured_visible"
    PRIVILEGED = "privileged"
    DEBUG = "debug"


class EvidenceLevel(StrEnum):
    E0 = "E0"
    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    E5 = "E5"


class TickToken(StrictModel):
    epoch: int = Field(ge=0)
    tick: int = Field(ge=0)


class TickReceipt(StrictModel):
    epoch: int = Field(ge=0)
    start_tick: int = Field(ge=0)
    end_tick: int = Field(ge=0)
    action_seq: int = Field(ge=0)

    @model_validator(mode="after")
    def ticks_advance(self) -> "TickReceipt":
        if self.end_tick <= self.start_tick:
            raise ValueError("end_tick must be greater than start_tick")
        return self


class ActionReceipt(StrictModel):
    action_seq: int = Field(ge=0)


class GameEvent(StrictModel):
    seq: int = Field(ge=0)
    epoch: int = Field(ge=0)
    tick: int = Field(ge=0)
    kind: str = Field(min_length=1)
    actor: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ResetReceipt(StrictModel):
    token: TickToken
    fingerprint: str
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(StrictModel):
    passed: bool
    differences: dict[str, Any] = Field(default_factory=dict)


class Health(StrictModel):
    healthy: bool
    detail: str | None = None


class CapabilitySet(StrictModel):
    clock_mode: ClockMode
    exact_action_ticks: bool = False
    reset_mode: str
    event_lossless: bool = False
    headless: bool = False
    faster_than_realtime: float | None = Field(default=None, gt=0)


class AdapterDescriptor(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    version: str
    protocol_version: str = CORE_PROTOCOL_VERSION
    display_name: str
    tasks: tuple[str, ...]
    observation_profiles: tuple[str, ...]
    action_profiles: tuple[str, ...]
    capabilities: CapabilitySet


class AdapterConfig(StrictModel):
    game: str
    task: str
    observation_profile: str | None = None
    action_profile: str | None = None
    render_mode: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(StrictModel):
    id: str
    max_steps: int | None = Field(default=None, gt=0)
    parameters: dict[str, Any] = Field(default_factory=dict)


class StateView(StrictModel):
    token: TickToken
    observation: Any
    fingerprint: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


class TransitionView(StrictModel):
    receipt: TickReceipt
    observation: Any
    events: tuple[GameEvent, ...]

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


class Evaluation(StrictModel):
    reward_terms: dict[str, float] = Field(default_factory=dict)
    terminated: bool = False
    reason: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)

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
    checks: tuple[QualificationCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.status != QualificationStatus.FAILED for check in self.checks)
