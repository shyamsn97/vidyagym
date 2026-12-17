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
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from vidyagym.gym.images import png_chunk


def reward_terms(info: dict) -> dict[str, float]:
    """Use identical keys for single-step traces and episode totals."""
    terms = {}
    for name, value in (info.get("reward_terms") or {}).items():
        if isinstance(value, dict):
            terms.update({f"{name}.{key}": float(v) for key, v in value.items()})
        else:
            terms[name] = float(value)
    return terms


@dataclass
class Episode:
    seed: int | None
    policy: str = "random"
    fingerprint: str | None = None
    actions: list[Any] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    agent_returns: dict[str, float] = field(default_factory=dict)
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
    last_agent_rewards: dict[str, float] = field(default_factory=dict)

    def reward_summary(self) -> dict[str, Any]:
        """First positive step uses the same primary-agent reward as `ret`."""
        return {
            "reward_term_totals": self.reward_term_totals,
            "reward_term_hits": self.reward_term_hits,
            "first_positive_step": next((i for i, r in enumerate(self.rewards, 1) if r > 0), None),
        }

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


class EpisodeObserver(Protocol):
    """Read-only callbacks for one run. Observers never reset or step the environment."""

    def on_reset(self, episode: Episode, observation: Any, info: dict) -> None: ...
    def on_step(self, episode: Episode, observation: Any, info: dict) -> None: ...
    def on_end(self, episode: Episode) -> None: ...


class Rollout:
    """Plays episodes of `env`, one step at a time or a whole episode with a policy."""

    def __init__(self, env: gym.Env, *, observer: EpisodeObserver | None = None):
        self.env = env
        self.observer = observer
        self.observer_error: str | None = None
        self.observation: Any = None
        self.info: dict[str, Any] = {}
        self._episode: Episode | None = None

    @property
    def episode(self) -> Episode:
        if self._episode is None:
            raise RuntimeError("no episode yet; call reset() first")
        return self._episode

    def reset(self, seed: int | None = None, *, policy: str = "random", options: dict | None = None) -> Episode:
        if seed is not None:
            self.env.action_space.seed(seed)
        self.observation, info = self.env.reset(seed=seed, **({"options": options} if options else {}))
        self.info = info
        self._episode = Episode(seed, policy, fingerprint=info.get("fingerprint"))
        return self._episode

    def step(self, action: Any) -> float:
        episode = self.episode
        if episode.done:
            raise RuntimeError("the episode has ended; reset() for another")
        self.observation, raw_reward, raw_term, raw_trunc, info = self.env.step(action)
        self.info = info
        info = info.get("__common__", info)
        if isinstance(raw_reward, dict):
            primary_aid = next(iter(raw_reward)) if raw_reward else "agent_0"
            reward = float(raw_reward.get(primary_aid, 0.0))
            episode.last_agent_rewards = {str(a): float(v) for a, v in raw_reward.items()}
            for aid, val in episode.last_agent_rewards.items():
                episode.agent_returns[aid] = episode.agent_returns.get(aid, 0.0) + val
        else:
            reward = float(raw_reward)
        terminated = bool(raw_term.get("__all__", any(raw_term.values()))) if isinstance(raw_term, dict) else bool(raw_term)
        truncated = bool(raw_trunc.get("__all__", any(raw_trunc.values()))) if isinstance(raw_trunc, dict) else bool(raw_trunc)
        episode.actions.append(action)
        episode.rewards.append(reward)
        for term, val in reward_terms(info).items():
            episode.reward_term_totals[term] = episode.reward_term_totals.get(term, 0.0) + val
            if not math.isclose(val, 0.0):
                episode.reward_term_hits[term] = episode.reward_term_hits.get(term, 0) + 1
        episode.info = info
        prog = info.get("progress")
        if prog is not None:
            episode.progress.append(
                float(next(iter(prog.values()))) if isinstance(prog, dict) and prog else float(prog)
            )
        if terminated or truncated:
            episode.terminated, episode.truncated = terminated, truncated
            clean_end = bool(
                terminated or (truncated and info.get("truncation_reason") == "time_limit")
            )
            succ = info.get("success")
            any_succ = any(succ.values()) if isinstance(succ, dict) else bool(succ)
            episode.reason = info.get("terminal_reason") or info.get("truncation_reason")
            if truncated and info.get("truncation_reason") != "time_limit":
                episode.error = str(info.get("error", episode.reason))
            episode.success = bool(clean_end and any_succ and episode.error is None)
            episode.ended = time.monotonic()
        return reward

    def run(
        self,
        policy: Callable[[], Any] | None = None,
        *,
        seed: int | None,
        cap: int,
        label: str = "random",
        options: dict | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> Episode:
        """One episode: reset with `seed`, then step `policy()` until it ends or `cap` steps."""

        if policy is None:
            sampler = getattr(self.env, "sample_action", None)
            policy = sampler if callable(sampler) else self.env.action_space.sample
        episode = self.reset(seed, policy=label, options=options)
        self.observer_error = None
        try:
            if self.observer:
                self._notify(self.observer.on_reset, episode, self.observation, self.info)
            while not episode.done and episode.steps < cap:
                self.step(policy())
                if self.observer and self.observer_error is None:
                    self._notify(self.observer.on_step, episode, self.observation, self.info)
                if stop is not None and stop():
                    break
        except Exception as exc:
            episode.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            episode.ended = episode.ended or time.monotonic()
            if self.observer:
                self._notify(self.observer.on_end, episode)
        return episode

    def _notify(self, callback: Callable[..., None], *args: Any) -> None:
        # Capture errors must not change gameplay outcomes. Always attempt cleanup.
        try:
            callback(*args)
        except Exception as exc:
            self.observer_error = self.observer_error or f"{type(exc).__name__}: {exc}"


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


__all__ = ["Episode", "EpisodeObserver", "Rollout", "write_png"]
