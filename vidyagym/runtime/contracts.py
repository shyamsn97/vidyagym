"""Backend-neutral contracts implemented by generated adapter plugins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable

import gymnasium as gym

from vidyagym.schemas import (
    ActionReceipt,
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    Evaluation,
    GameEvent,
    Health,
    ResetReceipt,
    StateView,
    TaskSpec,
    TickReceipt,
    TickToken,
    TransitionView,
    VerificationResult,
    Visibility,
)


@runtime_checkable
class Clock(Protocol):
    async def barrier(self) -> TickToken:
        """Return the current stable game tick."""
        ...

    async def advance(self, ticks: int) -> TickReceipt:
        """Advance or observe the declared tick interval."""
        ...


@runtime_checkable
class Actuator(Protocol):
    space: gym.Space

    async def stage(self, action: Any) -> ActionReceipt:
        """Validate and stage an action before clock advancement."""
        ...


@runtime_checkable
class Sensor(Protocol):
    space: gym.Space
    visibility: Visibility

    async def capture(self, receipt: TickReceipt | ResetReceipt) -> Any:
        """Capture a value aligned with the supplied barrier receipt."""
        ...


@runtime_checkable
class EventSource(Protocol):
    async def drain(self, after_seq: int, through_tick: int) -> list[GameEvent]:
        """Drain the bounded, ordered event interval."""
        ...


@runtime_checkable
class ResetStrategy(Protocol):
    async def reset(self, seed: int | None, task: TaskSpec) -> ResetReceipt:
        """Restore or construct the requested task state."""
        ...

    async def verify(self, expected_fingerprint: str) -> VerificationResult:
        """Verify reset state independently of the reset operation."""
        ...


@runtime_checkable
class TaskEvaluator(Protocol):
    def begin(self, task: TaskSpec, initial: StateView) -> None:
        """Begin a new task episode."""
        ...

    def evaluate(self, transition: TransitionView) -> Evaluation:
        """Compute reward and termination from the bounded transition."""
        ...


@runtime_checkable
class Session(Protocol):
    clock: Clock
    actuator: Actuator
    sensors: Mapping[str, Sensor]
    events: EventSource
    reset_strategy: ResetStrategy

    async def health(self) -> Health:
        """Report whether the live session can serve a transition."""
        ...

    async def close(self) -> None:
        """Close session-owned resources idempotently."""
        ...


@runtime_checkable
class BackendDriver(Protocol):
    capabilities: CapabilitySet

    async def launch(self, config: AdapterConfig) -> Session:
        """Launch or connect and return one isolated session."""
        ...

    async def close(self) -> None:
        """Close driver-owned resources idempotently."""
        ...


@dataclass(frozen=True)
class AdapterBuild:
    """Fresh runtime components returned by an adapter plugin."""

    driver: BackendDriver
    evaluator: TaskEvaluator
    task: TaskSpec
    observation_space: gym.Space
    action_space: gym.Space


@runtime_checkable
class AdapterPlugin(Protocol):
    """Side-effect-free plugin factory discovered through Python entry points."""

    descriptor: AdapterDescriptor

    def create(self, config: AdapterConfig) -> AdapterBuild:
        """Create fresh, unlaunched runtime components."""
        ...
