"""The Gymnasium environment shared by every adapter plugin.

The game always runs live. With `until: period` a step follows rtgym: `step(action)` waits for
the current period to end, returns the observation read in it (the previous action was held
there), and starts the next period, which applies `action` at once. So the delay from an
observation to the action chosen from it is one period whatever the agent's speed, as long as it
decides within the period. With `until: ready` a step is synchronous: apply the action, wait
until the game accepts input again, return what it shows.
"""

from __future__ import annotations

import string
import threading
import warnings
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from vidyagym.runtime.actions import ActionConfig, ActionMap
from vidyagym.runtime.clock import ElasticClock, now, sleep_until
from vidyagym.runtime.contracts import GameAdapter, Task
from vidyagym.runtime.meter import Meter
from vidyagym.runtime.timing import Timing
from vidyagym.schemas import (
    AdapterConfig,
    CapabilitySet,
    GameEvent,
    Observed,
    Transition,
)

ObsMode = Literal["both", "pixels", "text", "state"]
TEXT_SPACE = gym.spaces.Text(max_length=4096, min_length=1, charset=string.printable)
EVENT_TOLERANCE_S = 0.005
"""Slack for event times derived from a round trip's midpoint."""


class ContractViolation(RuntimeError):
    """An adapter violated an invariant required by the contract or its claims."""


def require_frames(space: gym.Space) -> None:
    """Every environment observes RGB frames: a Dict space with an HxWx3 uint8 `pixels` Box."""

    pixels = space.spaces.get("pixels") if isinstance(space, gym.spaces.Dict) else None
    if not (
        isinstance(pixels, gym.spaces.Box)
        and pixels.dtype == np.uint8
        and len(pixels.shape) == 3
        and pixels.shape[2] == 3
    ):
        raise ContractViolation(
            "observation_space must be a Dict with a 'pixels' Box of shape (H, W, 3) and "
            f"dtype uint8 (frames from the game), got {space}"
        )


def with_frame(space: gym.Space, frame: Any) -> gym.Space:
    """`space` with its `pixels` Box resized to `frame` (`'640x360'` or `(width, height)`)."""

    from vidyagym.package.manifest import parse_resolution

    if frame is None:
        return space
    require_frames(space)
    width, height = parse_resolution(frame)
    pixels = gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8)
    return gym.spaces.Dict({**space.spaces, "pixels": pixels})


def require_observations(space: gym.Space, task: Any) -> None:
    """Every environment observes frames (from the game) and text (from `task.describe`)."""

    require_frames(space)
    for key in ("text", "actions"):
        if key in space.spaces:
            raise ContractViolation(
                f"the adapter must not provide {key!r}; VidyaEnv adds it"
            )
    if not callable(getattr(task, "describe", None)):
        raise ContractViolation(
            f"task {getattr(task, 'id', task)!r} needs describe(state) -> str, the text "
            "observation"
        )


def default_action(space: gym.Space) -> Any:
    """A valid do-nothing-ish element of `space` (zeros, clipped into the space)."""

    if isinstance(space, gym.spaces.Discrete):
        return np.int64(space.start)
    if isinstance(space, gym.spaces.Box):
        return np.clip(np.zeros(space.shape), space.low, space.high).astype(space.dtype)
    if isinstance(space, gym.spaces.MultiBinary):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete):
        return np.asarray(space.start, dtype=space.dtype)
    if isinstance(space, gym.spaces.Dict):
        return {key: default_action(sub) for key, sub in space.spaces.items()}
    if isinstance(space, gym.spaces.Tuple):
        return tuple(default_action(sub) for sub in space.spaces)
    return space.sample()


class StepValidator:
    """The ordering rules every observation must follow, given the one before it.

    Epochs match the reset, the observation reports the action that was sent (not an older
    one), event seqs strictly increase, and each event falls between the previous observation
    and this one. Violations raise `ContractViolation`; `check()` advances when valid.
    """

    def __init__(self) -> None:
        self.begin(None)

    def begin(self, epoch: int | None, t: float = 0.0) -> None:
        self.epoch = epoch
        self.t = t
        self.event_seq = -1

    def check(self, t: Transition, *, expected_seq: int | None = None) -> None:
        if t.epoch is not None and self.epoch is not None and t.epoch != self.epoch:
            raise ContractViolation(
                f"observation epoch {t.epoch} does not match reset epoch {self.epoch}"
            )
        if expected_seq is not None and t.action_seq is not None:
            if t.action_seq != expected_seq:
                raise ContractViolation(
                    f"observation reports action_seq {t.action_seq}, but action "
                    f"{expected_seq} was sent before it (stale observation)"
                )
        previous = self.event_seq
        for event in t.events:
            self._check_event(event, t, previous)
            previous = event.seq
        if t.t_end is not None:
            self.t = t.t_end
        self.event_seq = previous

    def _check_event(self, event: GameEvent, t: Transition, previous: int) -> None:
        if event.seq <= previous:
            raise ContractViolation(
                f"event sequence is not strictly increasing: {event.seq} after {previous}"
            )
        if event.epoch is not None and t.epoch is not None and event.epoch != t.epoch:
            raise ContractViolation(
                f"event {event.seq} belongs to epoch {event.epoch}, expected {t.epoch}"
            )
        if event.t is not None and t.t_end is not None:
            if not self.t - EVENT_TOLERANCE_S < event.t <= t.t_end + EVENT_TOLERANCE_S:
                raise ContractViolation(
                    f"event {event.seq} at {event.t:.3f}s is outside this step "
                    f"({self.t:.3f}s, {t.t_end:.3f}s]"
                )


@dataclass
class _Period:
    """What one period did (filled by the period thread)."""

    action: Any = None
    seq: int | None = None
    t_act: float = 0.0
    send_control: float | None = None
    get_obs: float | None = None
    late: bool = False
    observed: Observed | None = None
    error: Exception | None = None


class VidyaEnv(gym.Env):
    """Composes one `GameAdapter` and one `Task` into a validated real-time Gymnasium
    environment (see the module docstring for the step semantics)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        adapter: GameAdapter,
        task: Task,
        config: AdapterConfig,
        *,
        obs_mode: ObsMode = "both",
        capabilities: CapabilitySet | None = None,
        timing: Timing | None = None,
        timing_sources: tuple[str, ...] = (),
        actions: ActionConfig | None = None,
    ):
        require_observations(adapter.observation_space, task)
        self.adapter = adapter
        self.task = task
        self.config = config
        self.obs_mode = obs_mode
        self.timing_config = timing or Timing.from_dict(config.timing)
        self.timing_sources = timing_sources or (
            ("make",) if config.timing else ("defaults",)
        )
        self._declared_capabilities = capabilities or CapabilitySet()
        self.action_map = ActionMap(adapter.action_space, actions)
        """Policy actions (discretized) to the bridge's; see `vidyagym.runtime.actions`."""
        self.action_space = self.action_map.space
        self._noop = self.action_map.encode(getattr(adapter, "noop_action", None))
        self._default = self._noop if self._noop is not None else default_action(
            self.action_space
        )
        self.observation_space = self._select_space(self._full_space())
        self.render_mode = config.render_mode

        t = self.timing_config
        self.meter = Meter(t)
        self._clock = ElasticClock(t.period, t.capture_at, t.max_overrun)
        self._actions: deque[Any] = deque(
            [self._default] * t.action_buffer, maxlen=max(t.action_buffer, 1)
        )
        self._frames: deque[np.ndarray] = deque(maxlen=t.frame_stack)
        self._validator = StepValidator()
        self._thread: threading.Thread | None = None
        self._period: _Period | None = None
        self._previous_act: float | None = None
        self._last_raw: Any = None
        self._last_observation: Any = None
        self._t0 = 0.0
        self._t_returned: float | None = None
        self._previous_frame: tuple[int | None, int | None] = (None, None)
        self._warned = False
        self._steps = 0
        self._done = True
        self._closed = False

    # ------------------------------------------------------------------ spaces

    def _full_space(self) -> gym.spaces.Dict:
        spaces = dict(self.adapter.observation_space.spaces)
        t = self.timing_config
        if t.frame_stack > 1:
            pixels = spaces["pixels"]
            spaces["pixels"] = gym.spaces.Box(
                0, 255, shape=(t.frame_stack, *pixels.shape), dtype=np.uint8
            )
        spaces["text"] = TEXT_SPACE
        if t.action_buffer:
            spaces["actions"] = gym.spaces.Tuple([self.action_space] * t.action_buffer)
        return gym.spaces.Dict(spaces)

    def _select_space(self, space: gym.spaces.Dict) -> gym.Space:
        if self.obs_mode == "both":
            return space
        if self.obs_mode not in space.spaces:
            raise ValueError(f"obs_mode={self.obs_mode!r} needs a {self.obs_mode!r} key")
        return space[self.obs_mode]

    @property
    def capabilities(self) -> CapabilitySet:
        """Live claims reported by the adapter (e.g. a bridge `hello`), else declared ones."""

        live = getattr(self.adapter, "capabilities", None)
        return live if isinstance(live, CapabilitySet) else self._declared_capabilities

    @property
    def noop_action(self) -> Any:
        """The plugin's do-nothing action, or None if it declares none."""

        return self._noop

    def encode(self, action: Any) -> Any:
        """The `action_space` action nearest a bridge action (each continuous value becomes
        its nearest bin), e.g. for a task's `legal_actions`."""

        return self.action_map.encode(action)

    # ------------------------------------------------------------------ episodes

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("reset() called after close()")
        self._join()
        self._done = True
        self._clock.wait()
        task_options = self.task.reset_options(seed)
        result = self.adapter.reset(
            seed=seed, options={**task_options, **(options or {})}
        )
        self._check_raw_observation(result.observation, "reset")
        self.task.begin(result)
        self._begin(result.observation, result.epoch, steps=0)
        return self._last_observation, {
            "tick": result.tick,
            "t": 0.0,
            "epoch": result.epoch,
            "fingerprint": result.fingerprint,
            "reset": dict(result.info),
            "timing_config": self.timing_config.to_dict(),
            "timing_sources": list(self.timing_sources),
        }

    def _begin(self, observation: Any, epoch: int | None, *, steps: int) -> None:
        t = self.timing_config
        if t.reset_action_buffer or not self._actions:
            self._actions.extend([self._default] * t.action_buffer)
        else:
            self._actions[-1] = self._default
        self._frames.clear()
        self._previous_frame = (None, None)
        self.meter.begin_episode()
        self._t0 = now()
        self._validator.begin(epoch, 0.0)
        self._last_raw = observation
        self._last_observation = self._present(observation)
        self._steps = steps
        self._done = False
        self._previous_act = None
        if t.until == "period":
            self._start_period(self._noop)
        self._t_returned = now()

    def wait(self) -> None:
        """Release inputs and stop the decision clock until the next reset; the game keeps
        running (rtgym `wait`)."""

        self._join()
        self._clock.wait()
        if self._noop is not None and not self._closed:
            try:
                self.adapter.act(self.action_map.decode(self._noop))
            except Exception:
                pass

    @property
    def can_snapshot(self) -> bool:
        return self.capabilities.snapshot and callable(getattr(self.adapter, "snapshot", None))

    def snapshot(self) -> dict[str, Any]:
        """Save the game and task state mid-episode; `restore()` returns to it."""

        if not self.can_snapshot:
            raise RuntimeError("adapter does not support snapshot/restore")
        if self._done:
            raise RuntimeError("snapshot() needs a running episode")
        self._join()
        token = {
            "adapter": self.adapter.snapshot(),
            "task": deepcopy(self.task),
            "steps": self._steps,
        }
        return token

    def restore(self, token: dict[str, Any]) -> Any:
        """Return to a snapshot; the episode continues from there. Returns the observation."""

        if self._closed:
            raise RuntimeError("restore() called after close()")
        self._join()
        self._clock.wait()
        result = self.adapter.restore(token["adapter"])
        self._check_raw_observation(result.observation, "restore")
        self.task = deepcopy(token["task"])
        self._begin(result.observation, result.epoch, steps=token["steps"])
        return self._last_observation

    # ------------------------------------------------------------------ stepping

    def step(self, action: Any):
        if self._done:
            raise RuntimeError("step() called before reset() or after the episode ended")
        if not self.action_space.contains(action):
            raise ValueError(f"action outside action_space: {action!r}")
        t_called = now()
        inference = t_called - self._t_returned if self._t_returned is not None else None
        if self.timing_config.until == "period":
            self._join()
            period = self._period
            held = period.action if period else None
        else:
            period = self._ready_step(action)
            held = action
        joined = now()
        assert period is not None
        if period.error is not None:
            return self._truncate_on_error(period.error)
        observed = period.observed
        assert observed is not None
        try:
            self._check_raw_observation(observed.observation, "step")
            transition = self._transition(observed, held, period.seq)
            self._validator.check(transition, expected_seq=period.seq)
            result = self.task.evaluate(transition)
        except Exception:
            self._done = True
            self._join()
            raise
        self._steps += 1
        max_steps = getattr(self.task, "max_steps", None)
        time_limit = not result.terminated and max_steps is not None and self._steps >= max_steps
        self._actions.append(action)
        self._last_raw = observed.observation
        self._last_observation = self._present(observed.observation)
        timing = self._measure(period, observed, inference, joined - t_called, t_called)
        self._done = result.terminated or time_limit
        truncated = time_limit
        info: dict[str, Any] = {
            "tick": transition.tick,
            "t": transition.t_end,
            "epoch": transition.epoch,
            "action_seq": transition.action_seq,
            "events": [event.model_dump(mode="json") for event in transition.events],
            "reward_terms": dict(result.reward_terms),
            "metrics": dict(result.metrics),
            "timing": timing,
            **transition.info,
        }
        if not timing["ok"] and self.timing_config.on_violation == "raise" and not self._done:
            self._done = truncated = True
            info["truncation_reason"] = "timing"
            info["error"] = f"timing limits broken: {', '.join(timing['violations'])}"
        if result.progress is not None:
            info["progress"] = float(result.progress)
        if result.terminated:
            info["terminal_reason"] = result.reason
            info["success"] = result.success
        if time_limit:
            info["truncation_reason"] = "time_limit"
        if not self._done and self.timing_config.until == "period":
            self._start_period(action)
        elif self._done and self.timing_config.wait_on_done:
            self.wait()
        self._t_returned = now()
        return self._last_observation, result.reward, result.terminated, truncated, info

    def _truncate_on_error(self, exc: Exception):
        self._done = True
        reason = "step_timeout" if isinstance(exc, TimeoutError) else "adapter_error"
        if isinstance(exc, ContractViolation):
            raise exc
        self._t_returned = now()
        return (
            self._last_observation,
            0.0,
            False,
            True,
            {
                "tick": None,
                "t": now() - self._t0,
                "truncation_reason": reason,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )

    def _start_period(self, action: Any) -> None:
        self._period = _Period(action=action)
        self._thread = threading.Thread(
            target=self._run_period, args=(self._period,), name="vidyagym-period", daemon=True
        )
        self._thread.start()

    def _run_period(self, period: _Period) -> None:
        """Act at the period start, read the observation at the capture time, end with the
        period (rtgym `__send_act_get_obs_and_wait`)."""

        try:
            period.t_act = now()
            if period.action is not None:
                period.seq = self.adapter.act(self.action_map.decode(period.action))
            period.send_control = now() - period.t_act
            period.late = self._clock.begin()
            sleep_until(self._capture_time())
            began = now()
            period.observed = self.adapter.observe()
            period.get_obs = now() - began
            sleep_until(self._clock.t_end)
        except Exception as exc:
            period.error = exc

    def _capture_time(self) -> float:
        """The capture deadline; with `latency_ms`, early enough that the frame is that old
        when the period ends (`obs_age` checks it)."""

        clock, target = self._clock, self.timing_config.latency_ms
        if target is None:
            return clock.t_capture
        age = (self.meter.averages.get("frame_age") or (0.0, 0.0))[0]
        return min(max(clock.t_end - (target / 1000 - age), clock.t_start), clock.t_end)

    def _ready_step(self, action: Any) -> _Period:
        """Turn-based: act, wait at least one period, then until the game accepts input."""

        period = _Period(action=action)
        try:
            period.t_act = now()
            period.seq = self.adapter.act(self.action_map.decode(action))
            period.send_control = now() - period.t_act
            sleep_until(period.t_act + self.timing_config.period)
            began = now()
            period.observed = self.adapter.observe(ready_after=period.seq)
            period.get_obs = now() - began
        except Exception as exc:
            period.error = exc
        return period

    def _join(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._thread = None

    def _transition(self, observed: Observed, held: Any, seq: int | None) -> Transition:
        events = tuple(
            event.model_copy(update={"t": None if event.t is None else event.t - self._t0})
            for event in observed.events
        )
        return Transition(
            observation=observed.observation,
            events=events,
            epoch=observed.epoch,
            t_start=self._validator.t,
            t_end=observed.t - self._t0,
            action_seq=observed.action_seq,
            action=held,
            tick=observed.tick,
            info=dict(observed.info),
        )

    def _measure(
        self,
        period: _Period,
        observed: Observed,
        inference: float | None,
        join: float,
        t_called: float,
    ) -> dict[str, Any]:
        time_step = (
            period.t_act - self._previous_act if self._previous_act is not None else None
        )
        self._previous_act = period.t_act
        frame_time = observed.t - (observed.frame_age or 0.0)
        sample = {
            "inference_duration": inference,
            "join_duration": join,
            "send_control_duration": period.send_control,
            "get_obs_duration": period.get_obs,
            "time_step_duration": time_step,
            "frame_age": observed.frame_age,
            "frame_interval": observed.frame_interval,
            "distinct_frames": self._distinct_frames(observed),
            "obs_age": now() - frame_time,
            "step_duration": now() - t_called,
            "late": period.late,
        }
        timing = self.meter.record(sample)
        if not timing["ok"] and self.timing_config.on_violation == "warn" and not self._warned:
            warnings.warn(
                f"timing limits broken: {', '.join(timing['violations'])}", stacklevel=3
            )
            self._warned = True
        return timing

    def _distinct_frames(self, observed: Observed) -> int | None:
        """New frames since the previous step: the game's frame counter if it reports one,
        else whether the frame changed (0 or 1)."""

        pixels = observed.observation.get("pixels") if isinstance(
            observed.observation, dict
        ) else None
        digest = hash(pixels.tobytes()) if isinstance(pixels, np.ndarray) else None
        count, previous = self._previous_frame
        self._previous_frame = (observed.frames, digest)
        if observed.frames is not None and count is not None:
            return observed.frames - count
        if digest is None or previous is None:
            return None
        return int(digest != previous)

    def timing(self) -> Any:
        """rtgym-style benchmarks: `(average, deviation)` per measurement and the limits
        verdict, or every step's measurements with `benchmark="trace"`."""

        if self.timing_config.benchmark == "trace":
            return {"summary": self.meter.summary(), "trace": list(self.meter.trace)}
        return self.meter.summary()

    def probe_latency(self, timeout: float = 2.0) -> float | None:
        """Measure action-to-effect time with the plugin's `probe_action`; also reported as
        `latency` in later steps. Run it between episodes: it moves the game."""

        from vidyagym.runtime.probe import probe_latency

        self._join()
        latency = probe_latency(self.adapter, timeout=timeout)
        self.meter.latency = latency
        return latency

    # ------------------------------------------------------------------ observations

    def render(self):
        if isinstance(self._last_raw, dict):
            frame = self._last_raw.get("pixels")
            if isinstance(frame, np.ndarray):
                return frame
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._done = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        self.adapter.close()

    def _present(self, observation: dict[str, Any]) -> Any:
        full = {**observation, "text": self._text(observation.get("state"))}
        t = self.timing_config
        if t.frame_stack > 1:
            frame = observation["pixels"]
            if not self._frames:
                self._frames.extend([frame] * t.frame_stack)
            else:
                self._frames.append(frame)
            full["pixels"] = np.stack(list(self._frames))
        if t.action_buffer:
            full["actions"] = tuple(list(self._actions)[-t.action_buffer :])
        return full if self.obs_mode == "both" else full[self.obs_mode]

    def _text(self, state: Any) -> str:
        text = self.task.describe(state)
        if not isinstance(text, str) or text not in TEXT_SPACE:
            raise ContractViolation(
                f"describe() must return 1-{TEXT_SPACE.max_length} printable ASCII "
                f"characters, got {text!r:.80}"
            )
        return text

    def _check_raw_observation(self, observation: Any, where: str) -> None:
        if not self.adapter.observation_space.contains(observation):
            raise ContractViolation(
                f"{where} observation is outside the adapter observation_space"
            )
