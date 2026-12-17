"""Record state-only traces of real-time rollouts and replay them through tasks offline.

A trace is JSON lines: one `header` (environment, the resolved `Timing` and where it came from,
the host, task options), then a `reset` line per episode and a `step` line per step, each with
`t` (seconds since that episode's reset), the step's `timing` measurements, and the events with
their times. Pixels are left out; with `frames=True` each line keeps the frame's hash.
`vidyagym trace verify` checks a trace on its own (see `vidyagym.package.verify`).
"""

from __future__ import annotations

import json
import importlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.gym.codec import from_wire
from vidyagym.gym.traces.format import (
    ENV_INFO as ENV_INFO,
    ERROR_REASONS,
    frame_hash as frame_hash,
    frames_path as frames_path,
    header as header,
    strip_pixels,
)
from vidyagym.gym.contracts import Task
from vidyagym.gym.rollout import Rollout
from vidyagym.schemas import GameEvent, ResetResult, TaskResult, Transition

_strip_pixels = strip_pixels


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

    from vidyagym.gym.api import make
    from vidyagym.gym.wrappers import Record

    env = Record(
        make(env_id, record=False, **options),
        environment=env_id,
        code=_code(env_id),
        task_kwargs=options.get("task_kwargs"),
        frames=frames,
        pixels=pixels,
    )
    rollout = Rollout(env)
    try:
        for n in range(episodes):
            rollout.run(seed=seed + n, cap=steps)
            if not rollout.episode.done:
                env.unwrapped.wait()
    finally:
        env.close()
    return env.write(path)


def _code(env_id: str) -> str | None:
    try:
        return importlib.import_module("vidyagym.package.package").code_version(env_id)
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

    multi_agent_task = bool(getattr(task, "agents", None))

    def observation(raw: Any) -> Any:
        if (
            not multi_agent_task
            and isinstance(raw, dict)
            and "state" not in raw
            and len(raw) == 1
        ):
            inner = next(iter(raw.values()))
            if isinstance(inner, dict):
                raw = inner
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
