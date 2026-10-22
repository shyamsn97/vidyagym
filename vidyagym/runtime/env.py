"""The Gymnasium environment shared by every adapter plugin."""

from __future__ import annotations

import string
from copy import deepcopy
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from vidyagym.runtime.contracts import GameAdapter, Task
from vidyagym.schemas import AdapterConfig, CapabilitySet, GameEvent, Transition

ObsMode = Literal["both", "pixels", "text", "state"]
TEXT_SPACE = gym.spaces.Text(max_length=4096, min_length=1, charset=string.printable)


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


def require_observations(space: gym.Space, task: Any) -> None:
    """Every environment observes frames (from the game) and text (from `task.describe`)."""

    require_frames(space)
    if "text" in space.spaces:
        raise ContractViolation(
            "the adapter must not provide 'text'; the task builds it with describe(state)"
        )
    if not callable(getattr(task, "describe", None)):
        raise ContractViolation(
            f"task {getattr(task, 'id', task)!r} needs describe(state) -> str, the text "
            "observation"
        )


class VidyaEnv(gym.Env):
    """Composes one `GameAdapter` and one `Task` into a validated Gymnasium environment."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        adapter: GameAdapter,
        task: Task,
        config: AdapterConfig,
        *,
        obs_mode: ObsMode = "both",
        capabilities: CapabilitySet | None = None,
    ):
        require_observations(adapter.observation_space, task)
        self.adapter = adapter
        self.task = task
        self.config = config
        self.obs_mode = obs_mode
        self._declared_capabilities = capabilities or CapabilitySet()
        self.action_space = adapter.action_space
        self.observation_space = self._select_space(
            gym.spaces.Dict({**adapter.observation_space.spaces, "text": TEXT_SPACE})
        )
        self.render_mode = config.render_mode

        self._last_raw: Any = None
        self._last_observation: Any = None
        self._epoch: int | None = None
        self._tick: int | None = None
        self._action_seq: int | None = None
        self._event_seq = -1
        self._steps = 0
        self._done = True
        self._closed = False

    @property
    def capabilities(self) -> CapabilitySet:
        """Live claims reported by the adapter (e.g. a bridge `hello`), else declared ones."""

        live = getattr(self.adapter, "capabilities", None)
        return live if isinstance(live, CapabilitySet) else self._declared_capabilities

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("reset() called after close()")
        self._done = True
        task_options = self.task.reset_options(seed)
        result = self.adapter.reset(seed=seed, options={**task_options, **(options or {})})
        self._check_raw_observation(result.observation, "reset")
        self.task.begin(result)
        self._begin(result, steps=0)
        return self._last_observation, {
            "tick": result.tick,
            "epoch": result.epoch,
            "fingerprint": result.fingerprint,
            "reset": dict(result.info),
        }

    @property
    def noop_action(self) -> Any:
        """The plugin's do-nothing action, or None if it declares none."""

        return getattr(self.adapter, "noop_action", None)

    @property
    def can_snapshot(self) -> bool:
        return self.capabilities.snapshot and callable(
            getattr(self.adapter, "snapshot", None)
        )

    def snapshot(self) -> dict[str, Any]:
        """Save the game and task state mid-episode; `restore()` returns to it."""

        if not self.can_snapshot:
            raise RuntimeError("adapter does not support snapshot/restore")
        if self._done:
            raise RuntimeError("snapshot() needs a running episode")
        return {
            "adapter": self.adapter.snapshot(),
            "task": deepcopy(self.task),
            "steps": self._steps,
        }

    def restore(self, token: dict[str, Any]) -> Any:
        """Return to a snapshot; the episode continues from there. Returns the observation."""

        if self._closed:
            raise RuntimeError("restore() called after close()")
        result = self.adapter.restore(token["adapter"])
        self._check_raw_observation(result.observation, "restore")
        self.task = deepcopy(token["task"])
        self._begin(result, steps=token["steps"])
        return self._last_observation

    def _begin(self, result: Any, *, steps: int) -> None:
        self._last_raw = result.observation
        self._last_observation = self._select(self._with_text(result.observation))
        self._epoch = result.epoch
        self._tick = result.tick
        self._action_seq = None
        self._event_seq = -1
        self._steps = steps
        self._done = False

    def step(self, action: Any):
        if self._done:
            raise RuntimeError(
                "step() called before reset() or after the episode ended"
            )
        if not self.action_space.contains(action):
            raise ValueError(f"action outside action_space: {action!r}")

        try:
            transition = self.adapter.step(action)
            self._check_raw_observation(transition.observation, "step")
            self._check_transition(transition)
            self._check_events(transition)
            result = self.task.evaluate(transition)
        except ContractViolation:
            self._done = True
            raise
        except Exception as exc:
            self._done = True
            return (
                self._last_observation,
                0.0,
                False,
                True,
                {
                    "tick": self._tick,
                    "truncation_reason": "adapter_error",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

        self._steps += 1
        max_steps = getattr(self.task, "max_steps", None)
        time_limit = (
            not result.terminated and max_steps is not None and self._steps >= max_steps
        )
        self._last_raw = transition.observation
        self._last_observation = self._select(self._with_text(transition.observation))
        if transition.tick_end is not None:
            self._tick = transition.tick_end
        if transition.action_seq is not None:
            self._action_seq = transition.action_seq
        events = transition.events
        if events:
            self._event_seq = events[-1].seq
        self._done = result.terminated or time_limit
        info: dict[str, Any] = {
            "tick": self._tick,
            "action_seq": transition.action_seq,
            "events": [event.model_dump(mode="json") for event in events],
            "reward_terms": dict(result.reward_terms),
            "metrics": dict(result.metrics),
            **transition.info,
        }
        if result.progress is not None:
            info["progress"] = float(result.progress)
        if result.terminated:
            info["terminal_reason"] = result.reason
            info["success"] = result.success
        if time_limit:
            info["truncation_reason"] = "time_limit"
        return (
            self._last_observation,
            result.reward,
            result.terminated,
            time_limit,
            info,
        )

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
        self.adapter.close()

    def _with_text(self, observation: dict[str, Any]) -> dict[str, Any]:
        text = self.task.describe(observation.get("state"))
        if not isinstance(text, str) or text not in TEXT_SPACE:
            raise ContractViolation(
                f"describe() must return 1-{TEXT_SPACE.max_length} printable ASCII "
                f"characters, got {text!r:.80}"
            )
        return {**observation, "text": text}

    def _select_space(self, space: gym.spaces.Dict) -> gym.Space:
        if self.obs_mode == "both":
            return space
        if self.obs_mode not in space.spaces:
            raise ValueError(f"obs_mode={self.obs_mode!r} needs a {self.obs_mode!r} key")
        return space[self.obs_mode]

    def _select(self, observation: Any) -> Any:
        return observation if self.obs_mode == "both" else observation[self.obs_mode]

    def _check_raw_observation(self, observation: Any, where: str) -> None:
        if not self.adapter.observation_space.contains(observation):
            raise ContractViolation(
                f"{where} observation is outside the adapter observation_space"
            )

    def _check_transition(self, t: Transition) -> None:
        if t.epoch is not None and self._epoch is not None and t.epoch != self._epoch:
            raise ContractViolation(
                f"step epoch {t.epoch} does not match reset epoch {self._epoch}"
            )
        if t.tick_start is not None and self._tick is not None:
            if t.tick_start != self._tick:
                raise ContractViolation(
                    f"step starts at tick {t.tick_start}, previous state was tick {self._tick}"
                )
        if t.tick_start is not None and t.tick_end is not None:
            if t.tick_end <= t.tick_start:
                raise ContractViolation(
                    f"tick_end {t.tick_end} must be greater than tick_start {t.tick_start}"
                )
            if self.capabilities.exact_action_ticks:
                actual = t.tick_end - t.tick_start
                if actual != self.config.ticks_per_step:
                    raise ContractViolation(
                        f"exact clock advanced {actual} ticks, expected "
                        f"{self.config.ticks_per_step}"
                    )
        if t.action_seq is not None and self._action_seq is not None:
            if t.action_seq != self._action_seq + 1:
                raise ContractViolation(
                    f"action_seq {t.action_seq} does not follow {self._action_seq}"
                )

    def _check_events(self, t: Transition) -> None:
        previous = self._event_seq
        for event in t.events:
            self._check_event(event, t, previous)
            previous = event.seq

    def _check_event(self, event: GameEvent, t: Transition, previous: int) -> None:
        if event.seq <= previous:
            raise ContractViolation(
                f"event sequence is not strictly increasing: {event.seq} after {previous}"
            )
        if event.epoch is not None and t.epoch is not None and event.epoch != t.epoch:
            raise ContractViolation(
                f"event {event.seq} belongs to epoch {event.epoch}, expected {t.epoch}"
            )
        if (
            event.tick is not None
            and t.tick_start is not None
            and t.tick_end is not None
            and not t.tick_start < event.tick <= t.tick_end
        ):
            raise ContractViolation(
                f"event {event.seq}@{event.tick} is outside ({t.tick_start}, {t.tick_end}]"
            )
