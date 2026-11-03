"""Playing episodes: reset with a seed, step until the episode ends, and keep what happened.

`Rollout` drives one environment. Each episode is an `Episode` (actions, rewards, how it
ended); `Recorder`s watch the steps to save frames or traces as the episode goes.
"""

from __future__ import annotations

import struct
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


@dataclass
class Episode:
    seed: int | None
    policy: str = "random"
    fingerprint: str | None = None
    actions: list[Any] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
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


class Recorder:
    """Watches a rollout. Override the hooks you need."""

    def reset(self, episode: Episode, observation: Any, info: dict[str, Any]) -> None:
        pass

    def step(
        self,
        episode: Episode,
        action: Any,
        observation: Any,
        reward: float,
        info: dict[str, Any],
    ) -> None:
        pass


class Rollout:
    """Plays episodes of `env`, one step at a time or a whole episode with a policy."""

    def __init__(self, env: gym.Env, recorders: Iterable[Recorder] = ()):
        self.env = env
        self.recorders = list(recorders)
        self.observation: Any = None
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
        self._episode = Episode(seed, policy, fingerprint=info.get("fingerprint"))
        for recorder in self.recorders:
            recorder.reset(self._episode, self.observation, info)
        return self._episode

    def step(self, action: Any) -> float:
        episode = self.episode
        if episode.done:
            raise RuntimeError("the episode has ended; reset() for another")
        self.observation, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        episode.actions.append(action)
        episode.rewards.append(reward)
        episode.info = info
        if info.get("progress") is not None:
            episode.progress.append(float(info["progress"]))
        if terminated or truncated:
            episode.terminated, episode.truncated = bool(terminated), bool(truncated)
            episode.success = bool(terminated and info.get("success"))
            episode.reason = info.get("terminal_reason") or info.get("truncation_reason")
            if truncated and info.get("truncation_reason") != "time_limit":
                episode.error = str(info.get("error", episode.reason))
            episode.ended = time.monotonic()
        for recorder in self.recorders:
            recorder.step(episode, action, self.observation, reward, info)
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

        policy = policy or self.env.action_space.sample
        episode = self.reset(seed, policy=label)
        while not episode.done and episode.steps < cap:
            self.step(policy())
        episode.ended = episode.ended or time.monotonic()
        return episode


class FrameRecorder(Recorder):
    """Save the observation frame at reset, every `every` steps, and at the end as PNGs."""

    def __init__(self, directory: Path, *, every: int = 1, scale: int = 4):
        self.directory = directory
        self.every = every
        self.scale = scale
        self.saved: list[Path] = []

    def reset(self, episode: Episode, observation: Any, info: dict[str, Any]) -> None:
        self._save(0, observation)

    def step(
        self,
        episode: Episode,
        action: Any,
        observation: Any,
        reward: float,
        info: dict[str, Any],
    ) -> None:
        if episode.steps % self.every == 0 or episode.done:
            self._save(episode.steps, observation)

    def _save(self, step: int, observation: Any) -> None:
        path = self.directory / f"step{step:03d}.png"
        self.saved.append(write_png(path, observation["pixels"], self.scale))


def write_png(path: Path, frame: Any, scale: int = 4) -> Path:
    """Save an RGB uint8 frame as a PNG, upscaled by `scale`."""

    image = np.repeat(np.repeat(np.asarray(frame, np.uint8), scale, 0), scale, 1)
    height, width, _ = image.shape
    rows = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return path


__all__ = ["Episode", "FrameRecorder", "Recorder", "Rollout", "write_png"]
