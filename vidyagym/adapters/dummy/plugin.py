"""Reference adapter with fault injection for qualification tests: a counter game that applies
each action the moment it arrives, so a run is deterministic given its actions."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.runtime import SimplePlugin
from vidyagym.runtime.clock import now
from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    GameEvent,
    Observed,
    PixelSync,
    ResetResult,
    TaskResult,
    Transition,
)

TIMING = {"step_hz": 100}
"""Fast enough that tests take a fraction of a second per episode."""


class DummyFault(StrEnum):
    NONE = "none"
    STALE_OBSERVATION = "stale_observation"
    OFF_BY_ONE_ACTION = "off_by_one_action"
    RESET_LEAK = "reset_leak"
    DUPLICATE_EVENT = "duplicate_event"
    STALE_SEQ = "stale_seq"
    SLOW_OBSERVE = "slow_observe"
    CRASH = "crash"
    BLANK_FRAMES = "blank_frames"
    STALE_FRAMES = "stale_frames"


CAPABILITIES = CapabilitySet(
    reset="construct",
    events_lossless=True,
    pixels=PixelSync.SYNCED,
    deterministic=True,
    headless=True,
    ready=True,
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
    probe_action = 1
    probe_region = (0, 8, 0, 8)

    def __init__(self, config: AdapterConfig):
        self.fault = DummyFault(config.options.get("fault", DummyFault.NONE))
        self.period = 1 / float(config.timing.get("step_hz", TIMING["step_hz"]))
        """Frames are drawn on demand, so there is no frame rate to report."""
        self.epoch = -1
        self.counter = 0
        self.shown = 0
        self.action_seq = -1
        self.previous_action = 0
        self.next_event_seq = 0
        self.events: list[GameEvent] = []
        self.closed = False

    def reset(self, seed: int | None = None, options: dict | None = None) -> ResetResult:
        del seed
        if self.closed:
            raise RuntimeError("adapter is closed")
        self.epoch += 1
        if self.fault != DummyFault.RESET_LEAK:
            self.counter = int((options or {}).get("counter", 0))
        self.shown = self.counter
        self.action_seq = -1
        self.previous_action = 0
        self.next_event_seq = 0
        self.events = []
        return ResetResult(
            observation=self._observation(self.counter),
            info={"counter": self.counter},
            epoch=self.epoch,
            tick=0,
            fingerprint=hashlib.sha256(f"{self.counter}".encode()).hexdigest(),
        )

    def act(self, action: Any) -> int:
        if self.fault == DummyFault.CRASH and self.action_seq >= 0:
            raise RuntimeError("injected dummy crash")
        action = int(action)
        if self.fault == DummyFault.OFF_BY_ONE_ACTION:
            action, self.previous_action = self.previous_action, action
        self.action_seq += 1
        self.shown, old = self.counter, self.counter
        self.counter = int(np.clip(self.counter + {0: 0, 1: 1, 2: -1}[action], -10, 10))
        if self.counter != old:
            event = GameEvent(
                seq=self.next_event_seq,
                epoch=self.epoch,
                t=now(),
                tick=self.action_seq + 1,
                kind="CounterChanged",
                payload={"old": old, "new": self.counter},
            )
            self.next_event_seq += 1
            self.events.append(event)
            if self.fault == DummyFault.DUPLICATE_EVENT:
                self.events.append(event)
        return self.action_seq

    def observe(self, *, ready_after: int | None = None, pixels: bool = True) -> Observed:
        del ready_after
        if self.fault == DummyFault.SLOW_OBSERVE:
            time.sleep(1.5 * self.period)
        events, self.events = tuple(self.events), []
        shown = self.shown if self.fault == DummyFault.STALE_OBSERVATION else self.counter
        drawn = self.shown if self.fault == DummyFault.STALE_FRAMES else None
        seq = self.action_seq
        if self.fault == DummyFault.STALE_SEQ and seq >= 0:
            seq -= 1
        return Observed(
            observation=self._observation(shown, drawn) if pixels else None,
            t=now(),
            events=events,
            epoch=self.epoch,
            action_seq=seq if seq >= 0 else None,
            ready=True,
            frame_age=0.0,
            tick=self.action_seq + 1,
        )

    def close(self) -> None:
        self.closed = True

    def _observation(self, counter: int, drawn: int | None = None) -> dict[str, Any]:
        drawn = counter if drawn is None else drawn
        color = np.uint8(0 if self.fault == DummyFault.BLANK_FRAMES else (drawn + 10) * 12)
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
                version="3.0.0",
                display_name="VidyaGym reference counter",
                tasks={"counter": "Reach a counter value of 3."},
                capabilities=CAPABILITIES,
                timing=TIMING,
            ),
            adapter=DummyAdapter,
            tasks={"counter": CounterTask},
        )

    def qualification_checks(
        self, options: dict[str, Any]
    ) -> list[tuple[str, Callable[[], None]]]:
        """Extra `qualify` checks only this reference adapter can run: it knows exactly what
        each action and reset must do."""

        from vidyagym.api import make

        def action_oracle() -> None:
            env = make("dummy/counter", **options)
            try:
                env.reset(seed=5)
                env.step(1)
                observation, _, terminated, truncated, info = env.step(0)
                if truncated:
                    raise AssertionError(f"transition truncated: {info}")
                if terminated:
                    raise AssertionError("counter terminated before reaching its target")
                if int(observation["state"]["counter"][0]) != 1:
                    raise AssertionError(
                        "the period holding the increment did not show counter 1"
                    )
                event = info["events"][-1]
                if event["kind"] != "CounterChanged" or event["payload"]["new"] != 1:
                    raise AssertionError("counter event does not describe the transition")
            finally:
                env.close()

        def crash_truncation() -> None:
            env = make("dummy/counter", fault="crash")
            try:
                env.reset(seed=5)
                env.step(1)
                _, reward, terminated, truncated, info = env.step(1)
                if reward != 0 or terminated or not truncated:
                    raise AssertionError("adapter crash did not produce a zero-reward truncation")
                if info.get("truncation_reason") != "adapter_error":
                    raise AssertionError("adapter crash has no typed truncation reason")
            finally:
                env.close()

        def reset_oracle() -> None:
            env = make("dummy/counter", **options)
            try:
                env.reset(seed=5)
                env.step(1)
                env.step(1)
                observation, _ = env.reset(seed=5)
                if int(observation["state"]["counter"][0]) != 0:
                    raise AssertionError("counter state leaked across reset")
            finally:
                env.close()

        return [
            ("dummy_action_oracle", action_oracle),
            ("dummy_reset_oracle", reset_oracle),
            ("crash_becomes_truncation", crash_truncation),
        ]
