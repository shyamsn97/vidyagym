"""Record state-only traces of real-time rollouts and replay them through tasks offline.

A trace is JSON lines: one `header` (environment, the resolved `Timing` and where it came from,
the host, task options), then a `reset` line per episode and a `step` line per step, each with
`t` (seconds since that episode's reset), the step's `timing` measurements, and the events with
their times. Pixels are left out; with `frames=True` each line keeps the frame's hash.
`vidyagym trace verify` checks a trace on its own (see `vidyagym.package.verify`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.bridge.codec import from_wire, to_wire
from vidyagym.rollout import Episode, Recorder, Rollout
from vidyagym.runtime import Task
from vidyagym.schemas import GameEvent, ResetResult, TaskResult, Transition

ENV_INFO = {
    "tick",
    "t",
    "epoch",
    "action_seq",
    "events",
    "reward_terms",
    "metrics",
    "timing",
    "progress",
    "terminal_reason",
    "success",
    "truncation_reason",
    "error",
}
"""Step info keys VidyaEnv adds; the rest came from the game's observation (`Transition.info`)."""

ERROR_REASONS = ("adapter_error", "step_timeout")
"""Step reasons for a failed step: the episode was cut short and the task never evaluated it."""


def _strip_pixels(observation: Any) -> Any:
    if isinstance(observation, dict) and "pixels" in observation:
        return {k: v for k, v in observation.items() if k != "pixels"}
    return observation


def frame_hash(observation: Any) -> str | None:
    pixels = observation.get("pixels") if isinstance(observation, dict) else None
    if not isinstance(pixels, np.ndarray):
        return None
    return hashlib.sha1(pixels.tobytes()).hexdigest()[:16]


@functools.cache
def host_summary() -> dict[str, Any]:
    from vidyagym import __version__
    from vidyagym.launch.launchers import host_os

    return {
        "os": host_os().value,
        "arch": platform.machine(),
        "cpu": _cpu(),
        "python": platform.python_version(),
        "vidyagym": __version__,
    }


def _cpu() -> str:
    import subprocess

    if platform.system() == "Darwin":
        found = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def header(
    env: gym.Env,
    environment: str | None = None,
    *,
    seed: int | None = None,
    task_kwargs: dict[str, Any] | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """The trace header for `env` (a `make()` environment)."""

    raw = env.unwrapped
    manifest = getattr(getattr(raw, "adapter", None), "manifest", None)
    noop = getattr(raw, "noop_action", None)
    return {
        "type": "header",
        "environment": environment,
        "seed": seed,
        "code": code,
        "timing": raw.timing_config.to_dict(),
        "timing_sources": list(getattr(raw, "timing_sources", ())),
        "capabilities": raw.capabilities.model_dump(mode="json"),
        "step_timeout_s": getattr(manifest, "step_timeout_s", None),
        "max_steps": getattr(raw.task, "max_steps", None),
        "noop_action": None if noop is None else to_wire(noop),
        "actions": raw.action_map.describe() if hasattr(raw, "action_map") else None,
        "host": dict(host_summary()),
        "task_kwargs": to_wire(task_kwargs or {}),
    }


class TraceRecorder(Recorder):
    """One JSON-ready line per reset and step (pixels omitted), after a header line."""

    def __init__(
        self,
        env: gym.Env | None = None,
        environment: str | None = None,
        *,
        task_kwargs: dict[str, Any] | None = None,
        code: str | None = None,
        frames: bool = False,
        pixels: bool = False,
    ) -> None:
        self.env = env
        self.environment = environment
        self.task_kwargs = task_kwargs
        self.code = code
        self.frames = frames or pixels
        self.pixels: dict[str, np.ndarray] | None = {} if pixels else None
        """Each distinct frame by hash, written next to the trace (`frames_path`)."""
        self.lines: list[dict[str, Any]] = []
        host_summary()

    def _frame(self, line: dict[str, Any], observation: Any) -> None:
        if not self.frames:
            return
        line["frame"] = key = frame_hash(observation)
        if self.pixels is not None and key is not None and key not in self.pixels:
            self.pixels[key] = np.asarray(observation["pixels"], np.uint8)

    def reset(self, episode: Episode, observation: Any, info: dict[str, Any]) -> None:
        if not self.lines and self.env is not None:
            self.lines.append(
                header(
                    self.env,
                    self.environment,
                    seed=episode.seed,
                    task_kwargs=self.task_kwargs,
                    code=self.code,
                )
            )
        line = {
            "type": "reset",
            "seed": episode.seed,
            "t": info.get("t", 0.0),
            "observation": to_wire(_strip_pixels(observation)),
            "epoch": info.get("epoch"),
            "tick": info.get("tick"),
            "fingerprint": info.get("fingerprint"),
            "reset": to_wire(info.get("reset", {})),
            "connection": getattr(
                getattr(getattr(self.env, "unwrapped", None), "adapter", None), "connections", None
            ),
        }
        self._frame(line, observation)
        self.lines.append(line)

    def step(
        self,
        episode: Episode,
        action: Any,
        observation: Any,
        reward: float,
        info: dict[str, Any],
    ) -> None:
        line = {
            "type": "step",
            "t": info.get("t"),
            "action": to_wire(action),
            "observation": to_wire(_strip_pixels(observation)),
            "events": info.get("events", []),
            "epoch": info.get("epoch"),
            "action_seq": info.get("action_seq"),
            "tick": info.get("tick"),
            "reward": reward,
            "reward_terms": info.get("reward_terms", {}),
            "terminated": episode.terminated,
            "truncated": episode.truncated,
            "reason": info.get("terminal_reason") or info.get("truncation_reason"),
            "error": info.get("error"),
            "timing": info.get("timing"),
            "info": to_wire({k: v for k, v in info.items() if k not in ENV_INFO}),
        }
        self._frame(line, observation)
        self.lines.append(line)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(line) for line in self.lines) + "\n", encoding="utf-8"
        )
        self.write_pixels(path)
        return path

    def write_pixels(self, trace: Path) -> Path | None:
        """Save the frames for `vidyagym trace render`, if recorded with `pixels=True`."""

        if not self.pixels:
            return None
        np.savez_compressed(frames_path(trace), **self.pixels)
        return frames_path(trace)


def frames_path(trace: str | Path) -> Path:
    """Where a trace's frames are kept: `run.json` -> `run.frames.npz`."""

    trace = Path(trace)
    return trace.with_name(trace.stem + ".frames.npz")


def record(
    env_id: str,
    path: str | Path,
    *,
    steps: int = 50,
    seed: int = 0,
    episodes: int = 1,
    frames: bool = False,
    pixels: bool = False,
    **options: Any,
) -> Path:
    """Run random actions for `episodes` episodes (seeds `seed`, `seed+1`, ...) of up to
    `steps` steps and write the trace; with `pixels` the frames go next to it
    (`frames_path`)."""

    import vidyagym

    env = vidyagym.make(env_id, **options)
    trace = TraceRecorder(
        env,
        env_id,
        task_kwargs=options.get("task_kwargs"),
        code=_code(env_id),
        frames=frames,
        pixels=pixels,
    )
    rollout = Rollout(env, [trace])
    try:
        for n in range(episodes):
            rollout.run(seed=seed + n, cap=steps)
            if not rollout.episode.done:
                env.unwrapped.wait()
    finally:
        env.close()
    return trace.write(path)


def _code(env_id: str) -> str | None:
    from vidyagym.session import code_version

    try:
        return code_version(env_id)
    except Exception:
        return None


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """A trace's lines: a JSONL trace, or the `trace` inside a session recording."""

    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("{") and "\n{" not in text.strip():
        data = json.loads(text)
        if isinstance(data, dict) and "trace" in data:
            return list(data["trace"])
        return [data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def episodes(lines: Iterable[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], list[dict]]]:
    """`(reset line, step lines)` per episode."""

    reset: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = []
    for line in lines:
        if line.get("type") == "reset":
            if reset is not None:
                yield reset, steps
            reset, steps = line, []
        elif line.get("type") == "step" and reset is not None:
            steps.append(line)
    if reset is not None:
        yield reset, steps


def restart_episodes(lines: Iterable[dict[str, Any]]) -> list[int]:
    """Episodes that began on a new bridge connection (the game restarted or was relaunched)."""

    found, previous = [], None
    for n, (reset, _) in enumerate(episodes(lines)):
        connection = reset.get("connection")
        if previous is not None and connection is not None and connection != previous:
            found.append(n)
        previous = connection if connection is not None else previous
    return found


def replay(
    task: Task,
    path: str | Path | list[dict[str, Any]],
    observation_space: gym.Space | None = None,
) -> list[TaskResult]:
    """Feed a recorded trace through `task`; returns one TaskResult per step.

    Each step is rebuilt as the `Transition` the task saw live: its observation, its events
    with their times, the step's time span, and the action the game held during it (with
    `until: period` that is the previous step's action)."""

    state_space = None
    if isinstance(observation_space, gym.spaces.Dict) and "state" in observation_space.spaces:
        state_space = observation_space["state"]

    def observation(raw: Any) -> Any:
        if state_space is not None and isinstance(raw, dict) and "state" in raw:
            return {**raw, "state": from_wire(raw["state"], state_space)}
        return raw

    lines = path if isinstance(path, list) else read_trace(path)
    head = next((line for line in lines if line.get("type") == "header"), {})
    pipelined = (head.get("timing") or {}).get("until", "period") == "period"
    results: list[TaskResult] = []
    for reset, steps in episodes(lines):
        task.reset_options(reset.get("seed"))
        task.begin(
            ResetResult(
                observation=observation(reset["observation"]),
                info=reset.get("reset") or {},
                epoch=reset.get("epoch"),
                tick=reset.get("tick"),
                fingerprint=reset.get("fingerprint"),
            )
        )
        previous_t, held = reset.get("t") or 0.0, head.get("noop_action")
        for item in steps:
            if item.get("reason") in ERROR_REASONS:
                continue
            action = item.get("action")
            events = tuple(GameEvent.model_validate(e) for e in item.get("events", []))
            results.append(
                task.evaluate(
                    Transition(
                        observation=observation(item["observation"]),
                        events=events,
                        epoch=item.get("epoch"),
                        t_start=previous_t,
                        t_end=item.get("t"),
                        action_seq=item.get("action_seq"),
                        action=held if pipelined else action,
                        tick=item.get("tick"),
                        info=item.get("info") or {},
                    )
                )
            )
            previous_t, held = item.get("t") or previous_t, action
    return results
