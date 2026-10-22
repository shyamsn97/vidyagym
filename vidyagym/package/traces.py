"""Record small state-only traces and replay them through tasks offline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.bridge.codec import from_wire, to_wire
from vidyagym.runtime import Task
from vidyagym.schemas import GameEvent, ResetResult, TaskResult, Transition


def _strip_pixels(observation: Any) -> Any:
    if isinstance(observation, dict) and "pixels" in observation:
        return {k: v for k, v in observation.items() if k != "pixels"}
    return observation


def record(
    env_id: str, path: str | Path, *, steps: int = 50, seed: int = 0, **options: Any
) -> Path:
    """Run random actions and write one JSON line per reset/step (pixels omitted)."""

    import vidyagym

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = vidyagym.make(env_id, **options)
    try:
        env.action_space.seed(seed)
        observation, info = env.reset(seed=seed)
        lines = [
            {
                "type": "reset",
                "seed": seed,
                "observation": to_wire(_strip_pixels(observation)),
                "epoch": info.get("epoch"),
                "tick": info.get("tick"),
                "fingerprint": info.get("fingerprint"),
            }
        ]
        for _ in range(steps):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            lines.append(
                {
                    "type": "step",
                    "action": to_wire(action),
                    "observation": to_wire(_strip_pixels(observation)),
                    "events": info.get("events", []),
                    "tick": info.get("tick"),
                    "action_seq": info.get("action_seq"),
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()
    path.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    return path


def replay(
    task: Task, path: str | Path, observation_space: gym.Space | None = None
) -> list[TaskResult]:
    """Feed a recorded trace through `task`; returns one TaskResult per step."""

    state_space = None
    if (
        isinstance(observation_space, gym.spaces.Dict)
        and "state" in observation_space.spaces
    ):
        state_space = observation_space["state"]

    def observation(raw: Any) -> Any:
        if state_space is not None and isinstance(raw, dict) and "state" in raw:
            return {**raw, "state": from_wire(raw["state"], state_space)}
        return raw

    results: list[TaskResult] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["type"] == "reset":
            task.reset_options(item.get("seed"))
            task.begin(
                ResetResult(
                    observation=observation(item["observation"]),
                    epoch=item.get("epoch"),
                    tick=item.get("tick"),
                    fingerprint=item.get("fingerprint"),
                )
            )
        else:
            events = tuple(GameEvent.model_validate(e) for e in item.get("events", []))
            results.append(
                task.evaluate(
                    Transition(
                        observation=observation(item["observation"]),
                        events=events,
                        tick_end=item.get("tick"),
                        action_seq=item.get("action_seq"),
                    )
                )
            )
    return results
