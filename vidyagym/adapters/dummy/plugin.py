"""Deterministic reference adapter with fault injection for qualification tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.runtime import AdapterBuild
from vidyagym.schemas import (
    ActionReceipt,
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    ClockMode,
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


class DummyFault(StrEnum):
    NONE = "none"
    STALE_OBSERVATION = "stale_observation"
    OFF_BY_ONE_ACTION = "off_by_one_action"
    RESET_LEAK = "reset_leak"
    DUPLICATE_EVENT = "duplicate_event"
    WRONG_TICKS = "wrong_ticks"
    CRASH = "crash"


@dataclass
class DummyState:
    fault: DummyFault
    epoch: int = -1
    tick: int = 0
    counter: int = 0
    previous_counter: int = 0
    action_seq: int = -1
    pending_action: int = 0
    previous_action: int = 0
    next_event_seq: int = 0
    events: list[GameEvent] = field(default_factory=list)
    closed: bool = False

    @property
    def fingerprint(self) -> str:
        value = f"{self.epoch}:{self.tick}:{self.counter}".encode()
        return hashlib.sha256(value).hexdigest()


class DummyActuator:
    space = gym.spaces.Discrete(3)

    def __init__(self, state: DummyState):
        self.state = state

    async def stage(self, action: Any) -> ActionReceipt:
        self.state.action_seq += 1
        self.state.pending_action = int(action)
        return ActionReceipt(action_seq=self.state.action_seq)


class DummyClock:
    def __init__(self, state: DummyState):
        self.state = state

    async def barrier(self) -> TickToken:
        return TickToken(epoch=self.state.epoch, tick=self.state.tick)

    async def advance(self, ticks: int) -> TickReceipt:
        if self.state.fault == DummyFault.CRASH:
            raise RuntimeError("injected dummy crash")
        start = self.state.tick
        self.state.previous_counter = self.state.counter
        action = self.state.pending_action
        if self.state.fault == DummyFault.OFF_BY_ONE_ACTION:
            action, self.state.previous_action = (
                self.state.previous_action,
                action,
            )
        delta = {0: 0, 1: 1, 2: -1}[action] * ticks
        self.state.counter = int(np.clip(self.state.counter + delta, -10, 10))
        advanced = ticks + 1 if self.state.fault == DummyFault.WRONG_TICKS else ticks
        self.state.tick += advanced
        if self.state.counter != self.state.previous_counter:
            event = GameEvent(
                seq=self.state.next_event_seq,
                epoch=self.state.epoch,
                tick=self.state.tick,
                kind="CounterChanged",
                payload={
                    "old": self.state.previous_counter,
                    "new": self.state.counter,
                },
            )
            self.state.events.append(event)
            self.state.next_event_seq += 1
            if self.state.fault == DummyFault.DUPLICATE_EVENT:
                self.state.events.append(event)
        return TickReceipt(
            epoch=self.state.epoch,
            start_tick=start,
            end_tick=self.state.tick,
            action_seq=self.state.action_seq,
        )


class CounterSensor:
    space = gym.spaces.Box(low=-10, high=10, shape=(1,), dtype=np.int32)
    visibility = Visibility.STRUCTURED_VISIBLE

    def __init__(self, state: DummyState):
        self.state = state

    async def capture(self, receipt: TickReceipt | ResetReceipt) -> np.ndarray:
        value = self.state.counter
        if self.state.fault == DummyFault.STALE_OBSERVATION and isinstance(
            receipt, TickReceipt
        ):
            value = self.state.previous_counter
        return np.asarray([value], dtype=np.int32)


class RgbSensor:
    space = gym.spaces.Box(low=0, high=255, shape=(8, 8, 3), dtype=np.uint8)
    visibility = Visibility.HUMAN

    def __init__(self, state: DummyState):
        self.state = state

    async def capture(self, receipt: TickReceipt | ResetReceipt) -> np.ndarray:
        value = self.state.counter
        if self.state.fault == DummyFault.STALE_OBSERVATION and isinstance(
            receipt, TickReceipt
        ):
            value = self.state.previous_counter
        color = np.uint8((value + 10) * 12)
        return np.full(self.space.shape, color, dtype=np.uint8)


class DummyEvents:
    def __init__(self, state: DummyState):
        self.state = state

    async def drain(self, after_seq: int, through_tick: int) -> list[GameEvent]:
        return [
            event
            for event in self.state.events
            if event.seq > after_seq and event.tick <= through_tick
        ]


class DummyReset:
    def __init__(self, state: DummyState):
        self.state = state

    async def reset(self, seed: int | None, task: TaskSpec) -> ResetReceipt:
        del seed, task
        self.state.epoch += 1
        self.state.tick = 0
        self.state.previous_counter = self.state.counter
        if self.state.fault != DummyFault.RESET_LEAK:
            self.state.counter = 0
        self.state.action_seq = -1
        self.state.pending_action = 0
        self.state.previous_action = 0
        self.state.next_event_seq = 0
        self.state.events.clear()
        return ResetReceipt(
            token=TickToken(epoch=self.state.epoch, tick=0),
            fingerprint=self.state.fingerprint,
            diagnostics={"counter": self.state.counter},
        )

    async def verify(self, expected_fingerprint: str) -> VerificationResult:
        matches = self.state.fingerprint == expected_fingerprint
        return VerificationResult(
            passed=matches,
            differences={} if matches else {"fingerprint": self.state.fingerprint},
        )


class DummySession:
    def __init__(self, state: DummyState):
        self.state = state
        self.clock = DummyClock(state)
        self.actuator = DummyActuator(state)
        self.sensors = {
            "counter": CounterSensor(state),
            "rgb": RgbSensor(state),
        }
        self.events = DummyEvents(state)
        self.reset_strategy = DummyReset(state)

    async def health(self) -> Health:
        return Health(healthy=not self.state.closed)

    async def close(self) -> None:
        self.state.closed = True


class DummyDriver:
    capabilities = CapabilitySet(
        clock_mode=ClockMode.EXACT_TICK_BARRIER,
        exact_action_ticks=True,
        reset_mode="native_snapshot",
        event_lossless=True,
        headless=True,
        faster_than_realtime=1000.0,
    )

    def __init__(self, fault: DummyFault):
        self.fault = fault
        self.session: DummySession | None = None

    async def launch(self, config: AdapterConfig) -> DummySession:
        del config
        if self.session is None:
            self.session = DummySession(DummyState(fault=self.fault))
        return self.session

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()


class CounterEvaluator:
    def __init__(self):
        self.target = 3

    def begin(self, task: TaskSpec, initial: StateView) -> None:
        self.target = int(task.parameters["target"])
        if int(initial.observation["counter"][0]) != 0:
            raise RuntimeError("counter task requires a zero-valued reset")

    def evaluate(self, transition: TransitionView) -> Evaluation:
        counter = int(transition.observation["counter"][0])
        changed = [
            event for event in transition.events if event.kind == "CounterChanged"
        ]
        if changed and changed[-1].payload["new"] != counter:
            raise RuntimeError("CounterChanged event disagrees with the observation")
        progress = 0.1 * sum(
            event.payload["new"] - event.payload["old"] for event in changed
        )
        success = counter >= self.target
        return Evaluation(
            reward_terms={
                "progress": progress,
                "success": 1.0 if success else 0.0,
            },
            terminated=success,
            reason="task_success" if success else None,
            metrics={"counter": float(counter)},
        )


class DummyPlugin:
    descriptor = AdapterDescriptor(
        id="dummy",
        version="1.0.0",
        display_name="VidyaGym deterministic counter",
        tasks=("counter",),
        observation_profiles=("pixels-and-semantic",),
        action_profiles=("discrete",),
        capabilities=DummyDriver.capabilities,
    )

    def create(self, config: AdapterConfig) -> AdapterBuild:
        fault = DummyFault(config.options.get("fault", DummyFault.NONE))
        sensors = {
            "counter": CounterSensor(DummyState(fault=fault)),
            "rgb": RgbSensor(DummyState(fault=fault)),
        }
        observation_space = gym.spaces.Dict(
            {name: sensor.space for name, sensor in sensors.items()}
        )
        return AdapterBuild(
            driver=DummyDriver(fault),
            evaluator=CounterEvaluator(),
            task=TaskSpec(id="counter", max_steps=10, parameters={"target": 3}),
            observation_space=observation_space,
            action_space=DummyActuator.space,
        )
