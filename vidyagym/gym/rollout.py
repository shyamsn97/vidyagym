"""Playing episodes: reset with a seed, step until the episode ends, and keep what happened.

`Rollout` drives one environment. Each episode is an `Episode` (actions, rewards, how it
ended); wrap the environment in `vidyagym.wrappers.Record` to keep its trace.
"""

from __future__ import annotations

import math
import struct
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.images import png_chunk


@dataclass
class Episode:
    seed: int | None
    policy: str = "random"
    fingerprint: str | None = None
    actions: list[Any] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    reward_term_totals: dict[str, float] = field(default_factory=dict)
    reward_term_hits: dict[str, int] = field(default_factory=dict)
    progress: list[float] = field(default_factory=list)
    success: bool = False
    terminated: bool = False
    truncated: bool = False
    reason: str | None = None
    error: str | None = None
    info: dict[str, Any] = field(default_factory=dict)
    """The latest step's info."""
    began: float = field(default_factory=time.monotonic)
    ended: float | None = None

    @property
    def ret(self) -> float:
        return float(sum(self.rewards))

    @property
    def steps(self) -> int:
        return len(self.rewards)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def complete(self) -> bool:
        """Ended by termination or the time limit (not a step cap or an error)."""

        return self.error is None and self.done

    @property
    def steps_per_s(self) -> float:
        seconds = (self.ended or time.monotonic()) - self.began
        return self.steps / max(seconds, 1e-6)


class Rollout:
    """Plays episodes of `env`, one step at a time or a whole episode with a policy."""

    def __init__(self, env: gym.Env):
        self.env = env
        self.observation: Any = None
        self.info: dict[str, Any] = {}
        self._episode: Episode | None = None

    @property
    def episode(self) -> Episode:
        if self._episode is None:
            raise RuntimeError("no episode yet; call reset() first")
        return self._episode

    def reset(self, seed: int | None = None, *, policy: str = "random") -> Episode:
        if seed is not None:
            self.env.action_space.seed(seed)
        self.observation, info = self.env.reset(seed=seed)
        self.info = info
        self._episode = Episode(seed, policy, fingerprint=info.get("fingerprint"))
        return self._episode

    def step(self, action: Any) -> float:
        episode = self.episode
        if episode.done:
            raise RuntimeError("the episode has ended; reset() for another")
        self.observation, reward, terminated, truncated, info = self.env.step(action)
        self.info = info
        reward = float(reward)
        episode.actions.append(action)
        episode.rewards.append(reward)
        for term, val in (info.get("reward_terms") or {}).items():
            fval = float(val)
            episode.reward_term_totals[term] = (
                episode.reward_term_totals.get(term, 0.0) + fval
            )
            if not math.isclose(fval, 0.0):
                episode.reward_term_hits[term] = episode.reward_term_hits.get(term, 0) + 1
        episode.info = info
        if info.get("progress") is not None:
            episode.progress.append(float(info["progress"]))
        if terminated or truncated:
            episode.terminated, episode.truncated = bool(terminated), bool(truncated)
            clean_end = bool(
                terminated or (truncated and info.get("truncation_reason") == "time_limit")
            )
            episode.success = bool(clean_end and info.get("success"))
            episode.reason = info.get("terminal_reason") or info.get("truncation_reason")
            if truncated and info.get("truncation_reason") != "time_limit":
                episode.error = str(info.get("error", episode.reason))
            episode.ended = time.monotonic()
        return reward

    def run(
        self,
        policy: Callable[[], Any] | None = None,
        *,
        seed: int | None,
        cap: int,
        label: str = "random",
    ) -> Episode:
        """One episode: reset with `seed`, then step `policy()` until it ends or `cap` steps."""

        if policy is None:
            sampler = getattr(self.env, "sample_action", None)
            policy = sampler if callable(sampler) else self.env.action_space.sample
        episode = self.reset(seed, policy=label)
        while not episode.done and episode.steps < cap:
            self.step(policy())
        episode.ended = episode.ended or time.monotonic()
        return episode


def write_png(path: Path, frame: Any, scale: int = 4) -> Path:
    """Save an RGB uint8 frame as a PNG, upscaled by `scale`."""

    image = np.repeat(np.repeat(np.asarray(frame, np.uint8), scale, 0), scale, 1)
    height, width, _ = image.shape
    rows = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(rows))
        + png_chunk(b"IEND", b"")
    )
    return path


__all__ = ["Episode", "Rollout", "write_png"]
