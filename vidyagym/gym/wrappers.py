"""Gymnasium wrappers for VidyaGym environments.

`Record` is the one recorder: `make()` applies it, and `vidyagym play`, `vidyagym session`, and
`vidyagym trace record` use it, so every trajectory is the same trace that `vidyagym trace show`,
`trace render`, `trace verify`, and `qualify` read.
"""

from __future__ import annotations

import json
import importlib
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.codec import to_wire
from vidyagym.gym.env import ENV_INFO
from vidyagym.gym.traces.format import (
    agent_pixels,
    first_pixels,
    frame_hash,
    frame_hashes,
    frames_path,
    header,
    strip_pixels,
)
from vidyagym.gym.actions import ActionConfig, DiscreteActions
from vidyagym.gym.rollout import write_png

RUN_LOG = "index.jsonl"
"""Each saved recording's environment, code, options, and checksum, in the order saved."""


def history_dir(environment: str) -> Path:
    """`~/.vidyagym/runs/<id>-<task>/`, where `make()` records by default."""

    from vidyagym.paths import home

    return home() / "runs" / re.sub(r"[^\w.-]+", "-", environment)


def next_record_path(directory: Path, environment: str, seed: int | None) -> Path:
    stem = f"{environment.replace('/', '-')}-seed{seed}"
    path, n = directory / f"{stem}.json", 2
    while path.exists():
        path, n = directory / f"{stem}-{n}.json", n + 1
    return path


class _Forward(gym.Wrapper):
    def __getattr__(self, name: str) -> Any:
        """`env.task`, `env.wait()`, `env.capabilities` keep working through the wrapper."""

        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return getattr(self.env, name)
        except AttributeError:
            return getattr(self.env.unwrapped, name)


class ActionHistory(_Forward):
    """Add the last policy actions to observations without coupling history to the clock."""

    def __init__(self, env: gym.Env, length: int, *, reset: bool = True):
        super().__init__(env)
        self.length = length
        self.reset_history = reset
        self._default = getattr(env, "noop_action", None)
        if self._default is None:
            from vidyagym.gym.env import default_action

            self._default = default_action(env.action_space)
        self._actions: deque[Any] = deque(maxlen=max(length, 1))
        if length:
            assert isinstance(env.observation_space, gym.spaces.Dict)
            self.observation_space = gym.spaces.Dict(
                {
                    **env.observation_space.spaces,
                    "actions": gym.spaces.Tuple([env.action_space] * length),
                }
            )

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        if self.reset_history or not self._actions:
            self._actions.clear()
            self._actions.extend([self._default] * self.length)
        elif self.length:
            self._actions[-1] = self._default
        return self._add(observation), info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._actions.append(action)
        return self._add(observation), reward, terminated, truncated, info

    def _add(self, observation: dict[str, Any]) -> dict[str, Any]:
        if not self.length:
            return observation
        return {**observation, "actions": tuple(self._actions)}


class FrameStack(_Forward):
    """Stack the last N pixel observations, oldest first."""

    def __init__(self, env: gym.Env, count: int):
        super().__init__(env)
        has_pixels = (
            isinstance(env.observation_space, gym.spaces.Dict)
            and "pixels" in env.observation_space.spaces
        )
        self.count = count if has_pixels else 1
        self._frames: deque[np.ndarray] = deque(maxlen=self.count)
        if self.count > 1:
            assert isinstance(env.observation_space, gym.spaces.Dict)
            pixels = env.observation_space["pixels"]
            self.observation_space = gym.spaces.Dict(
                {
                    **env.observation_space.spaces,
                    "pixels": gym.spaces.Box(
                        0, 255, shape=(self.count, *pixels.shape), dtype=np.uint8
                    ),
                }
            )

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        self._frames.clear()
        return self._add(observation), info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._add(observation), reward, terminated, truncated, info

    def _add(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.count == 1:
            return observation
        frame = observation["pixels"]
        if not self._frames:
            self._frames.extend([frame] * self.count)
        else:
            self._frames.append(frame)
        return {**observation, "pixels": np.stack(self._frames)}


class SelectObservation(_Forward):
    """Expose one observation key while leaving the canonical environment dictionary-shaped."""

    def __init__(self, env: gym.Env, mode: str):
        super().__init__(env)
        self.mode = mode
        if mode != "both":
            assert isinstance(env.observation_space, gym.spaces.Dict)
            if mode not in env.observation_space.spaces:
                raise ValueError(f"obs_mode={mode!r} needs a {mode!r} key")
            self.observation_space = env.observation_space[mode]

    def observation(self, observation: dict[str, Any]) -> Any:
        return observation if self.mode == "both" else observation[self.mode]

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        return self.observation(observation), info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(observation), reward, terminated, truncated, info


def presentation_wrappers(
    env: gym.Env,
    *,
    actions: ActionConfig,
    action_buffer: int,
    reset_action_buffer: bool,
    frame_stack: int,
    obs_mode: str,
) -> gym.Env:
    """Compose the stable policy-facing action and observation behavior used by ``make``."""

    env = DiscreteActions(env, actions)
    env = ActionHistory(env, action_buffer, reset=reset_action_buffer)
    env = FrameStack(env, frame_stack)
    return SelectObservation(env, obs_mode)


class Record(_Forward):
    """Records every reset and step as trace lines (pixels left out, a header line first).

    With `directory`, each episode is saved there when it ends, when the next `reset()` starts,
    on `save()`, or on `close()`: `<id>-<task>-seed<N>.json` (the actions, rewards, outcome, and
    trace) plus a line in `index.jsonl`, the files `qualify` reads; `saved` lists them, and
    `path` names the next one. Without `directory`, `lines` keeps every episode and `write(path)`
    saves them as one JSONL trace.

    `frames` keeps each observation's frame hash (`trace verify --frames`); `pixels` also keeps
    the frames themselves, written next to the trace (`<file>.frames.npz`) for `trace render`.
    """

    def __init__(
        self,
        env: gym.Env,
        directory: str | os.PathLike[str] | None = None,
        *,
        environment: str | None = None,
        code: str | None = None,
        options: dict[str, Any] | None = None,
        task_kwargs: dict[str, Any] | None = None,
        frames: bool = False,
        pixels: bool = False,
        recorded_by: str | None = None,
    ):
        super().__init__(env)
        from vidyagym._version import __version__
        config = getattr(env.unwrapped, "config", None)
        self.environment = environment or (
            f"{config.game}/{config.task}" if config is not None else None
        )
        self.directory = Path(directory) if directory is not None else None
        if code is None:
            code_version = importlib.import_module(
                "vidyagym.package.package"
            ).code_version
            try:
                code = code_version(self.environment or "")
            except (LookupError, ModuleNotFoundError):
                inspect_fn = getattr(env.unwrapped, "inspect", None)
                snap = inspect_fn() if callable(inspect_fn) else None
                code = snap.source_fingerprint.sha256 if snap is not None else None
        self.code = code
        self.options = options or {}
        self.task_kwargs = task_kwargs
        self.frames = frames or pixels
        self.pixels: dict[str, np.ndarray] | None = {} if pixels else None
        self.recorded_by = recorded_by or f"vidyagym {__version__}"
        self.lines: list[dict[str, Any]] = []
        self.path: Path | None = None
        self.saved: list[Path] = []
        self._episode: dict[str, Any] | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self.save()
        observation, info = self.env.reset(seed=seed, options=options)
        if not self.lines:
            self.lines.append(
                header(
                    self.env,
                    self.environment,
                    seed=seed,
                    task_kwargs=self.task_kwargs,
                    code=self.code,
                )
            )
        common = info.get("__common__", info) if isinstance(info, dict) else {}
        self._episode = {
            "start": len(self.lines),
            "seed": seed,
            "fingerprint": common.get("fingerprint"),
            "actions": [],
            "rewards": [],
            "success": False,
            "reason": None,
        }
        line = {
            "type": "reset",
            "seed": seed,
            "t": common.get("t", 0.0),
            "observation": to_wire(strip_pixels(observation)),
            "epoch": common.get("epoch"),
            "tick": common.get("tick"),
            "fingerprint": common.get("fingerprint"),
            "reset": to_wire(common.get("reset", {})),
            "connection": getattr(getattr(self.env.unwrapped, "adapter", None), "connections", None),
        }
        self._frame(line, observation)
        self.lines.append(line)
        return observation, info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        episode = self._episode
        if episode is None:
            return observation, reward, terminated, truncated, info
        common = info.get("__common__", info) if isinstance(info, dict) else {}
        if isinstance(reward, dict):
            reward_scalar = float(sum(float(v) for v in reward.values()))
            reward_wire: Any = {str(k): float(v) for k, v in reward.items()}
        else:
            reward_scalar = float(reward)
            reward_wire = reward_scalar
        term_all = (
            bool(terminated.get("__all__", any(terminated.values())))
            if isinstance(terminated, dict)
            else bool(terminated)
        )
        trunc_all = (
            bool(truncated.get("__all__", any(truncated.values())))
            if isinstance(truncated, dict)
            else bool(truncated)
        )
        episode["actions"].append(to_wire(action))
        episode["rewards"].append(reward_scalar)
        reason = common.get("terminal_reason") or common.get("truncation_reason")
        if term_all or trunc_all:
            clean_end = bool(
                term_all or (trunc_all and common.get("truncation_reason") == "time_limit")
            )
            success = common.get("success")
            if isinstance(success, dict):
                success = any(bool(v) for v in success.values())
            episode["success"] = bool(clean_end and success)
            episode["reason"] = reason
        line = {
            "type": "step",
            "t": common.get("t"),
            "action": to_wire(action),
            "observation": to_wire(strip_pixels(observation)),
            "events": common.get("events", []),
            "epoch": common.get("epoch"),
            "action_seq": common.get("action_seq"),
            "tick": common.get("tick"),
            "reward": reward_wire,
            "reward_terms": common.get("reward_terms", {}),
            "terminated": term_all,
            "truncated": trunc_all,
            "reason": reason,
            "error": common.get("error"),
            "timing": common.get("timing"),
            "info": to_wire({k: v for k, v in common.items() if k not in ENV_INFO}),
        }
        self._frame(line, observation)
        self.lines.append(line)
        if term_all or trunc_all:
            self.save()
        return observation, reward, terminated, truncated, info

    def _frame(self, line: dict[str, Any], observation: Any) -> None:
        if not self.frames:
            return
        line["frame"] = key = frame_hash(observation)
        per_agent = agent_pixels(observation)
        if per_agent:
            hashes = frame_hashes(observation)
            line["frames"] = hashes
            if self.pixels is not None:
                for aid, px in per_agent.items():
                    digest = hashes[aid]
                    if digest not in self.pixels:
                        self.pixels[digest] = np.asarray(px, np.uint8)
            return
        pixels = first_pixels(observation)
        if self.pixels is not None and key is not None and key not in self.pixels and pixels is not None:
            self.pixels[key] = np.asarray(pixels, np.uint8)

    def save(self) -> Path | None:
        """Save the current episode now (with `directory`); returns its file, if it had steps."""

        episode, self._episode = self._episode, None
        if self.directory is None or episode is None:
            return None
        lines = [{**self.lines[0], "seed": episode["seed"]}, *self.lines[episode["start"] :]]
        del self.lines[1:]
        frames = self.pixels
        if self.pixels is not None:
            self.pixels = {}
        if not episode["actions"]:
            return None
        path, self.path = self.path or next_record_path(
            self.directory, self.environment or "env", episode["seed"]
        ), None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "environment": self.environment,
                    "seed": episode["seed"],
                    "fingerprint": episode["fingerprint"],
                    "actions": episode["actions"],
                    "rewards": episode["rewards"],
                    "success": episode["success"],
                    "terminal_reason": episode["reason"],
                    "recorded_by": self.recorded_by,
                    "code": self.code,
                    "options": self.options,
                    "timing": lines[0].get("timing"),
                    "trace": lines,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if frames:
            np.savez_compressed(frames_path(path), **frames)
        from vidyagym.gym.evidence import RunStore

        RunStore(path.parent).append(
            path,
            environment=self.environment,
            code=self.code,
            options=self.options,
        )
        self.saved.append(path)
        return path

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Every recorded line as one JSONL trace (frames next to it with `pixels`)."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(line) for line in self.lines) + "\n", encoding="utf-8")
        if self.pixels:
            np.savez_compressed(frames_path(path), **self.pixels)
        return path

    def close(self) -> None:
        try:
            self.save()
        finally:
            super().close()


class SaveFrames(_Forward):
    """Saves the frame at reset, every `every` steps, and at the end as PNGs in `directory`."""

    def __init__(self, env: gym.Env, directory: str | os.PathLike[str], *, every: int = 1, scale: int = 4):
        super().__init__(env)
        self.directory = Path(directory)
        self.every = every
        self.scale = scale
        self.saved: list[Path] = []
        self._steps = 0

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        self._steps = 0
        self._save(observation)
        return observation, info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        term_done = bool(terminated.get("__all__", any(terminated.values()))) if isinstance(terminated, dict) else bool(terminated)
        trunc_done = bool(truncated.get("__all__", any(truncated.values()))) if isinstance(truncated, dict) else bool(truncated)
        if self._steps % self.every == 0 or term_done or trunc_done:
            self._save(observation)
        return observation, reward, terminated, truncated, info

    def _save(self, observation: Any) -> None:
        pixels = first_pixels(observation)
        if pixels is None:
            return
        path = self.directory / f"step{self._steps:03d}.png"
        self.saved.append(write_png(path, pixels, self.scale))


__all__ = [
    "ActionHistory",
    "DiscreteActions",
    "FrameStack",
    "Record",
    "SaveFrames",
    "SelectObservation",
    "history_dir",
    "next_record_path",
    "presentation_wrappers",
]
