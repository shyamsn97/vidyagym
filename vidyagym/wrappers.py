"""Gymnasium wrappers for VidyaGym environments.

`Record` is the one recorder: `make()` applies it, and `vidyagym play`, `vidyagym session`, and
`vidyagym trace record` use it, so every trajectory is the same trace that `vidyagym trace show`,
`trace render`, `trace verify`, and `qualify` read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.bridge.codec import to_wire
from vidyagym.package.traces import ENV_INFO, _strip_pixels, frame_hash, frames_path, header
from vidyagym.rollout import write_png
from vidyagym.runtime.actions import DiscreteActions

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
        return getattr(self.env, name)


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
        from vidyagym import __version__
        from vidyagym.package.traces import _code

        config = getattr(env.unwrapped, "config", None)
        self.environment = environment or (
            f"{config.game}/{config.task}" if config is not None else None
        )
        self.directory = Path(directory) if directory is not None else None
        self.code = code if code is not None else _code(self.environment or "")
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
        self._episode = {
            "start": len(self.lines),
            "seed": seed,
            "fingerprint": info.get("fingerprint"),
            "actions": [],
            "rewards": [],
            "success": False,
            "reason": None,
        }
        line = {
            "type": "reset",
            "seed": seed,
            "t": info.get("t", 0.0),
            "observation": to_wire(_strip_pixels(observation)),
            "epoch": info.get("epoch"),
            "tick": info.get("tick"),
            "fingerprint": info.get("fingerprint"),
            "reset": to_wire(info.get("reset", {})),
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
        episode["actions"].append(to_wire(action))
        episode["rewards"].append(float(reward))
        reason = info.get("terminal_reason") or info.get("truncation_reason")
        if terminated or truncated:
            episode["success"] = bool(terminated and info.get("success"))
            episode["reason"] = reason
        line = {
            "type": "step",
            "t": info.get("t"),
            "action": to_wire(action),
            "observation": to_wire(_strip_pixels(observation)),
            "events": info.get("events", []),
            "epoch": info.get("epoch"),
            "action_seq": info.get("action_seq"),
            "tick": info.get("tick"),
            "reward": float(reward),
            "reward_terms": info.get("reward_terms", {}),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "reason": reason,
            "error": info.get("error"),
            "timing": info.get("timing"),
            "info": to_wire({k: v for k, v in info.items() if k not in ENV_INFO}),
        }
        self._frame(line, observation)
        self.lines.append(line)
        if terminated or truncated:
            self.save()
        return observation, reward, terminated, truncated, info

    def _frame(self, line: dict[str, Any], observation: Any) -> None:
        if not self.frames:
            return
        line["frame"] = key = frame_hash(observation)
        if self.pixels is not None and key is not None and key not in self.pixels:
            self.pixels[key] = np.asarray(observation["pixels"], np.uint8)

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
        entry = {
            "file": path.name,
            "environment": self.environment,
            "code": self.code,
            "options": self.options,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        with (path.parent / RUN_LOG).open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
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
        if self._steps % self.every == 0 or terminated or truncated:
            self._save(observation)
        return observation, reward, terminated, truncated, info

    def _save(self, observation: Any) -> None:
        path = self.directory / f"step{self._steps:03d}.png"
        self.saved.append(write_png(path, observation["pixels"], self.scale))


__all__ = [
    "DiscreteActions",
    "Record",
    "SaveFrames",
    "history_dir",
    "next_record_path",
]
