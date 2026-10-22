"""Deterministic reference adapter with fault injection for qualification tests."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.runtime import SimplePlugin
from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    ClockMode,
    GameEvent,
    PixelSync,
    ResetResult,
    TaskResult,
    Transition,
)


class DummyFault(StrEnum):
    NONE = "none"
    STALE_OBSERVATION = "stale_observation"
    OFF_BY_ONE_ACTION = "off_by_one_action"
    RESET_LEAK = "reset_leak"
    DUPLICATE_EVENT = "duplicate_event"
    WRONG_TICKS = "wrong_ticks"
    CRASH = "crash"
    BLANK_FRAMES = "blank_frames"
    STALE_FRAMES = "stale_frames"


CAPABILITIES = CapabilitySet(
    clock=ClockMode.EXACT_TICK,
    exact_action_ticks=True,
    reset="construct",
    events_lossless=True,
    pixels=PixelSync.SYNCED,
    deterministic=True,
    headless=True,
    faster_than_realtime=1000.0,
)


class DummyAdapter:
    """A counter game: action 1 increments, 2 decrements, 0 does nothing."""

    observation_space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, shape=(8, 8, 3), dtype=np.uint8),
            "state": gym.spaces.Dict(
                {"counter": gym.spaces.Box(-10, 10, shape=(1,), dtype=np.int32)}
            ),
        }
    )
    action_space = gym.spaces.Discrete(3)
    noop_action = 0
    capabilities = CAPABILITIES

    def __init__(self, config: AdapterConfig):
        self.fault = DummyFault(config.options.get("fault", DummyFault.NONE))
        self.ticks_per_step = config.ticks_per_step
        self.epoch = -1
        self.tick = 0
        self.counter = 0
        self.action_seq = -1
        self.previous_action = 0
        self.next_event_seq = 0
        self.closed = False

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> ResetResult:
        del seed
        if self.closed:
            raise RuntimeError("adapter is closed")
        self.epoch += 1
        self.tick = 0
        if self.fault != DummyFault.RESET_LEAK:
            self.counter = int((options or {}).get("counter", 0))
        self.action_seq = -1
        self.previous_action = 0
        self.next_event_seq = 0
        return ResetResult(
            observation=self._observation(self.counter),
            info={"counter": self.counter},
            epoch=self.epoch,
            tick=0,
            fingerprint=hashlib.sha256(f"{self.counter}".encode()).hexdigest(),
        )

    def step(self, action: Any) -> Transition:
        if self.fault == DummyFault.CRASH:
            raise RuntimeError("injected dummy crash")
        action = int(action)
        if self.fault == DummyFault.OFF_BY_ONE_ACTION:
            action, self.previous_action = self.previous_action, action
        self.action_seq += 1
        start = self.tick
        old = self.counter
        delta = {0: 0, 1: 1, 2: -1}[action] * self.ticks_per_step
        self.counter = int(np.clip(self.counter + delta, -10, 10))
        ticks = self.ticks_per_step + (self.fault == DummyFault.WRONG_TICKS)
        self.tick += ticks
        events: list[GameEvent] = []
        if self.counter != old:
            event = GameEvent(
                seq=self.next_event_seq,
                epoch=self.epoch,
                tick=self.tick,
                kind="CounterChanged",
                payload={"old": old, "new": self.counter},
            )
            self.next_event_seq += 1
            events.append(event)
            if self.fault == DummyFault.DUPLICATE_EVENT:
                events.append(event)
        shown = old if self.fault == DummyFault.STALE_OBSERVATION else self.counter
        drawn = old if self.fault == DummyFault.STALE_FRAMES else None
        return Transition(
            observation=self._observation(shown, drawn),
            events=tuple(events),
            epoch=self.epoch,
            tick_start=start,
            tick_end=self.tick,
            action_seq=self.action_seq,
        )

    def close(self) -> None:
        self.closed = True

    def _observation(self, counter: int, drawn: int | None = None) -> dict[str, Any]:
        drawn = counter if drawn is None else drawn
        color = np.uint8(
            0 if self.fault == DummyFault.BLANK_FRAMES else (drawn + 10) * 12
        )
        return {
            "pixels": np.full((8, 8, 3), color, dtype=np.uint8),
            "state": {"counter": np.asarray([counter], dtype=np.int32)},
        }


class CounterTask:
    id = "counter"
    max_steps = 10

    def __init__(self, target: int = 3):
        self.target = target

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {"counter": 0}

    def begin(self, initial: ResetResult) -> None:
        if int(initial.observation["state"]["counter"][0]) != 0:
            raise RuntimeError("counter task requires a reset to 0")

    def describe(self, state: Any) -> str:
        counter = int(state["counter"][0])
        return (
            f"The counter is {counter}; reach {self.target}. "
            "Action 1 adds one, 2 subtracts one, 0 waits."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        counter = int(transition.observation["state"]["counter"][0])
        changed = [e for e in transition.events if e.kind == "CounterChanged"]
        if changed and changed[-1].payload["new"] != counter:
            raise RuntimeError("CounterChanged event disagrees with the observation")
        progress = 0.1 * sum(e.payload["new"] - e.payload["old"] for e in changed)
        success = counter >= self.target
        return TaskResult(
            reward_terms={"progress": progress, "success": 1.0 if success else 0.0},
            terminated=success,
            reason="task_success" if success else None,
            metrics={"counter": float(counter)},
            progress=float(np.clip(counter / self.target, 0.0, 1.0)),
            success=success,
        )


class DummyPlugin(SimplePlugin):
    def __init__(self):
        super().__init__(
            AdapterDescriptor(
                id="dummy",
                version="2.0.0",
                display_name="VidyaGym deterministic counter",
                tasks={"counter": "Reach a counter value of 3."},
                capabilities=CAPABILITIES,
            ),
            adapter=DummyAdapter,
            tasks={"counter": CounterTask},
        )
