"""The strict Gymnasium façade shared by every adapter plugin."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

import gymnasium as gym
import numpy as np
from anyio.from_thread import start_blocking_portal

from vidyagym.runtime.contracts import AdapterBuild, Session
from vidyagym.schemas import (
    AdapterConfig,
    GameEvent,
    ResetReceipt,
    StateView,
    TickReceipt,
    TransitionView,
)

T = TypeVar("T")


class ContractViolation(RuntimeError):
    """An adapter violated an invariant required by its declared capabilities."""


class VidyaEnv(gym.Env):
    """Synchronous Gymnasium view over asynchronous game integration components."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self, build: AdapterBuild, config: AdapterConfig, ticks_per_step: int = 1
    ):
        if ticks_per_step <= 0:
            raise ValueError("ticks_per_step must be positive")
        self._build = build
        self._config = config
        self._ticks_per_step = ticks_per_step
        self.observation_space = build.observation_space
        self.action_space = build.action_space
        self.render_mode = config.render_mode

        self._portal_context = start_blocking_portal(backend="asyncio")
        self._portal = self._portal_context.__enter__()
        self._session: Session | None = None
        self._last_observation: Any = None
        self._epoch: int | None = None
        self._tick: int | None = None
        self._event_seq = -1
        self._steps = 0
        self._done = True
        self._closed = False

    def _call(self, func: Callable[..., T], *args: Any) -> T:
        return self._portal.call(func, *args)

    def _ensure_session(self) -> Session:
        if self._session is None:
            self._session = self._call(self._build.driver.launch, self._config)
            if self._session.actuator.space != self.action_space:
                raise ContractViolation(
                    "plugin action_space does not match the launched actuator"
                )
            sensor_space = gym.spaces.Dict(
                {name: sensor.space for name, sensor in self._session.sensors.items()}
            )
            if sensor_space != self.observation_space:
                raise ContractViolation(
                    "plugin observation_space does not match the launched sensors"
                )
        return self._session

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("reset() called after close()")
        session = self._ensure_session()
        try:
            health = self._call(session.health)
            if not health.healthy:
                raise RuntimeError(health.detail or "adapter session is unhealthy")
            receipt = self._call(session.reset_strategy.reset, seed, self._build.task)
            verification = self._call(
                session.reset_strategy.verify, receipt.fingerprint
            )
            if not verification.passed:
                raise ContractViolation(
                    f"reset verification failed: {verification.differences}"
                )
            observation = self._capture(session, receipt)
            self._check_observation(observation)
            self._build.evaluator.begin(
                self._build.task,
                StateView(
                    token=receipt.token,
                    observation=observation,
                    fingerprint=receipt.fingerprint,
                ),
            )
        except Exception:
            self._done = True
            raise

        self._last_observation = observation
        self._epoch = receipt.token.epoch
        self._tick = receipt.token.tick
        self._event_seq = -1
        self._steps = 0
        self._done = False
        return observation, {
            "tick": self._tick,
            "reset": receipt.diagnostics,
        }

    def step(self, action: Any):
        if self._done or self._session is None:
            raise RuntimeError(
                "step() called before reset() or after the episode ended"
            )
        if not self.action_space.contains(action):
            raise ValueError(f"action outside action_space: {action!r}")

        try:
            action_receipt = self._call(self._session.actuator.stage, action)
            receipt = self._call(self._session.clock.advance, self._ticks_per_step)
            self._check_receipt(receipt, action_receipt.action_seq)
            observation = self._capture(self._session, receipt)
            self._check_observation(observation)
            events = self._call(
                self._session.events.drain,
                self._event_seq,
                receipt.end_tick,
            )
            self._check_events(events, receipt)
            evaluation = self._build.evaluator.evaluate(
                TransitionView(
                    receipt=receipt,
                    observation=observation,
                    events=tuple(events),
                )
            )
        except ContractViolation:
            self._done = True
            raise
        except Exception as exc:
            self._done = True
            cause = f"{type(exc).__name__}: {exc}"
            return (
                self._last_observation,
                0.0,
                False,
                True,
                {
                    "tick": self._tick,
                    "truncation_reason": "adapter_error",
                    "error": cause,
                },
            )

        self._steps += 1
        time_limit = (
            not evaluation.terminated
            and self._build.task.max_steps is not None
            and self._steps >= self._build.task.max_steps
        )
        self._last_observation = observation
        self._tick = receipt.end_tick
        if events:
            self._event_seq = events[-1].seq
        self._done = evaluation.terminated or time_limit
        info = {
            "tick": receipt.end_tick,
            "action_seq": receipt.action_seq,
            "event_range": (events[0].seq, events[-1].seq) if events else None,
            "events": [
                event.model_dump(mode="json", exclude={"epoch"}) for event in events
            ],
            "reward_terms": evaluation.reward_terms,
            "metrics": evaluation.metrics,
        }
        if evaluation.terminated:
            info["terminal_reason"] = evaluation.reason
        if time_limit:
            info["truncation_reason"] = "time_limit"
        return (
            observation,
            evaluation.reward,
            evaluation.terminated,
            time_limit,
            info,
        )

    def render(self):
        if isinstance(self._last_observation, dict):
            frame = self._last_observation.get("rgb")
            if isinstance(frame, np.ndarray):
                return frame
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._session is not None:
                self._call(self._session.close)
            self._call(self._build.driver.close)
        finally:
            self._portal_context.__exit__(None, None, None)

    def _capture(
        self, session: Session, receipt: TickReceipt | ResetReceipt
    ) -> dict[str, Any]:
        return {
            name: self._call(sensor.capture, receipt)
            for name, sensor in session.sensors.items()
        }

    def _check_observation(self, observation: dict[str, Any]) -> None:
        if not self.observation_space.contains(observation):
            raise ContractViolation("captured observation is outside observation_space")

    def _check_receipt(self, receipt: TickReceipt, action_seq: int) -> None:
        if receipt.epoch != self._epoch:
            raise ContractViolation(
                f"step epoch {receipt.epoch} does not match reset epoch {self._epoch}"
            )
        if receipt.start_tick != self._tick:
            raise ContractViolation(
                f"step starts at {receipt.start_tick}, previous step ended at {self._tick}"
            )
        if receipt.action_seq != action_seq:
            raise ContractViolation(
                f"clock receipt action_seq {receipt.action_seq} != staged action_seq {action_seq}"
            )
        if self._build.driver.capabilities.exact_action_ticks:
            actual = receipt.end_tick - receipt.start_tick
            if actual != self._ticks_per_step:
                raise ContractViolation(
                    f"exact clock advanced {actual} ticks, expected {self._ticks_per_step}"
                )

    def _check_events(self, events: list[GameEvent], receipt: TickReceipt) -> None:
        previous = self._event_seq
        for event in events:
            if event.epoch != receipt.epoch:
                raise ContractViolation(
                    f"event {event.seq} belongs to epoch {event.epoch}, expected {receipt.epoch}"
                )
            if not receipt.start_tick < event.tick <= receipt.end_tick:
                raise ContractViolation(
                    f"event {event.seq}@{event.tick} is outside "
                    f"({receipt.start_tick}, {receipt.end_tick}]"
                )
            if event.seq <= previous:
                raise ContractViolation(
                    f"event sequence is not strictly increasing: {event.seq} after {previous}"
                )
            previous = event.seq
