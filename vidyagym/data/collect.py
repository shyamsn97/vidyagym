"""First-class Python API for mixed-policy trajectory collection (`vidyagym.collect`)."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.data.dataset import VidyaDataset
from vidyagym.data.policies import resolve_named_policy
from vidyagym.data.recorder import parse_hw
from vidyagym.data.writer import environment_id, record
from vidyagym.gym.input_space import STANDARD_CAMERA_AXES
from vidyagym.gym.rollout import Rollout

_LOG = logging.getLogger(__name__)

# Relative delta/impulse controls whose per-decision displacement must be divided across
# `action_repeat` sub-steps (unlike held keys/buttons which stay pressed on every sub-step).
_DELTA_ACTION_KEYS: frozenset[str] = frozenset(
    (*STANDARD_CAMERA_AXES, "scroll", "mouse_dx", "mouse_dy", "look_x", "look_y", "aim_x", "aim_y")
)


def _split_action_for_repeat(action: Any, repeat: int) -> Any:
    """Scale relative delta controls by `1 / repeat` while keeping held keys/buttons intact."""
    if repeat <= 1 or not isinstance(action, Mapping):
        return action
    out: dict[Any, Any] = {}
    for k, v in action.items():
        if isinstance(v, Mapping):
            out[k] = _split_action_for_repeat(v, repeat)
        elif str(k).lower() in _DELTA_ACTION_KEYS:
            if isinstance(v, np.ndarray):
                out[k] = (v.astype(np.float32) / float(repeat)).astype(v.dtype)
            elif isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)):
                out[k] = float(v) / float(repeat)
            else:
                out[k] = v
        else:
            out[k] = v
    return out


def _choose_policy_tags(policies: Mapping[str, float], episodes: int, rng: np.random.Generator) -> list[str]:
    names = list(policies.keys())
    weights = np.asarray([float(policies[k]) for k in names], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Policy mix weights must sum to a positive number")
    probs = weights / weights.sum()
    # Stratified exact quotas (largest-remainder method) + shuffle so small datasets honor the mix
    exact = probs * float(episodes)
    counts = np.floor(exact).astype(int)
    rem = int(episodes - int(counts.sum()))
    if rem > 0:
        order = np.argsort(-(exact - counts))
        for idx in order[:rem]:
            counts[idx] += 1
    tags: list[str] = []
    for name, c in zip(names, counts.tolist()):
        tags.extend([str(name)] * int(c))
    rng.shuffle(tags)
    return tags


def collect(
    env_or_id: str | os.PathLike[str] | gym.Env,
    out: str | os.PathLike[str],
    *,
    episodes: int | None = None,
    policy: Any = None,
    split: str | None = None,
    decisions: int | None = None,
    hours: float | None = None,
    describe=None,
    workers: int = 1,
    worker_options: list[dict] | None = None,
    resume: bool = False,
    policies: Mapping[str, float] | Mapping[str, Any] | None = None,
    policy_objects: Mapping[str, Any] | None = None,
    frame: str | tuple[int, int] | None = "640x360",
    fps: int = 10,
    speed: float | None = None,
    action_repeat: int = 1,
    record_video: bool = True,
    max_steps: int | None = None,
    reset_skip_frames: int = 0,
    seed: int = 1000,
    val_frac: float | None = None,
    start_episode_idx: int | None = None,
    task_kwargs: dict[str, Any] | None = None,
    reset_options: dict[str, Any] | None = None,
    env_options: dict[str, Any] | None = None,
) -> VidyaDataset:
    """Run a policy for a bounded batch and return its finalized dataset.

    Works identically for 1-agent and N-agent environments, offline pre-collection, and online
    Dyna world-model rounds (appending to an existing `out` directory automatically).
    When `env_or_id` is an environment id, `fps` configures both `make(..., fps=fps)` (`step_hz`)
    and MP4 encoding rate; set `action_repeat > 1` to query slow policies every `action_repeat`
    frames while still stepping and recording every frame at `fps`.
    """
    if policy is not None and (policies is not None or policy_objects is not None):
        raise ValueError("Pass policy or a policy mix, not both")
    if split is not None and (split not in {"train", "val", "test"} or val_frac is not None):
        raise ValueError("Pass a train/val/test split or val_frac, not both")
    if sum(v is not None for v in (episodes, decisions, hours)) > 1:
        raise ValueError("Choose only one target: episodes, decisions or hours")
    if decisions is None and hours is None and episodes is None:
        episodes = 50
    if any(
        not isinstance(v, int) or v <= 0
        for v in (episodes, decisions, fps, action_repeat, max_steps, workers)
        if v is not None
    ):
        raise ValueError("Expected positive integer recording settings")
    if hours is not None and not (math.isfinite(hours) and hours > 0):
        raise ValueError("Expected positive finite hours")
    if speed is not None and not (math.isfinite(speed) and speed > 0):
        raise ValueError("Expected positive finite speed")
    if episodes is None and (policies is not None or val_frac is not None or reset_skip_frames):
        raise ValueError("Volume targets require a single policy, one split and no skipped prefix")
    if val_frac is not None and not 0 <= val_frac <= 1:
        raise ValueError("val_frac must be in [0, 1]")
    if workers > 1 or resume or worker_options is not None:
        from .workers import collect_shards

        if policies is not None or policy_objects or val_frac is not None or start_episode_idx is not None:
            raise ValueError("Sharded runs require policy= and one split")
        return collect_shards(
            env_or_id,
            Path(out),
            workers,
            worker_options,
            resume,
            policy=policy,
            split=split or "train",
            episodes=episodes,
            decisions=decisions,
            hours=hours,
            describe=describe,
            fps=fps,
            speed=speed,
            action_repeat=action_repeat,
            frame=frame,
            record_video=record_video,
            max_steps=max_steps,
            seed=seed,
            env_options=env_options,
            task_kwargs=task_kwargs,
            reset_skip_frames=reset_skip_frames,
            reset_options=reset_options,
        )

    if policy is not None:
        name = (
            str(policy)
            if isinstance(policy, (str, Path))
            else getattr(policy, "__name__", type(policy).__name__)
        )
        if ".py:" in name:
            name = Path(name.split(":", 1)[0]).stem
        policies, policy_objects = {name: 1.0}, {name: policy}
    mix = dict(policies) if policies is not None else {"random": 1.0}
    if episodes is None and len(mix) != 1:
        raise ValueError("Expected a single policy")
    tags = _choose_policy_tags(mix, episodes or 1, np.random.default_rng(seed))
    if val_frac is None:
        val_frac = 0.10 if policy is None and split is None else 0.0
    n_val = int(round(episodes * val_frac)) if episodes and episodes >= 5 else 0

    owns_env = not isinstance(env_or_id, gym.Env)
    env_id = str(env_or_id) if owns_env else None
    if owns_env:
        from vidyagym.gym.api import make

        opts = dict(env_options or {})
        merged_task_kwargs = dict(opts.pop("task_kwargs", None) or {})
        if task_kwargs:
            merged_task_kwargs.update(task_kwargs)
        has_explicit_step_hz = isinstance(opts.get("timing"), Mapping) and "step_hz" in opts["timing"]
        if not has_explicit_step_hz:
            opts.setdefault("fps", float(fps))
        if speed is not None:
            opts["speed"] = float(speed)
        if frame is not None and record_video:
            hw = parse_hw(frame)
            if hw is not None:
                opts.setdefault("frame", f"{hw[1]}x{hw[0]}")
        env = make(
            env_or_id,
            task_kwargs=merged_task_kwargs or None,
            record=False,
            record_pixels=False,
            **opts,
        )
    else:
        env = env_or_id
        env_id = environment_id(env)

    try:
        resolved = {}
        for idx, tag in enumerate(dict.fromkeys(tags)):
            target = (policy_objects or {}).get(tag, tag)
            resolved[tag] = resolve_named_policy(target, env, env_id=env_id, seed=seed + idx * 97)
        with record(
            env,
            out,
            env_id=env_id,
            fps=fps,
            frame=frame,
            action_repeat=action_repeat,
            record_video=record_video,
            reset_skip_frames=reset_skip_frames,
            describe=describe,
            start_episode_idx=start_episode_idx,
        ) as wrapped:
            rollout = Rollout(wrapped)
            i = used = 0
            elapsed = 0.0
            while episodes is None or i < episodes:
                tag = tags[i] if episodes else tags[0]
                actor = resolved[tag]
                subset = split or ("val" if episodes and i >= episodes - n_val else "train")
                wrapped.begin_episode(policy=tag, split=subset, policy_revision=actor.revision)
                cap = max_steps or (2**63 - 1)
                if decisions:
                    cap = min(cap, (decisions - used) * action_repeat)
                action = None

                def choose():
                    nonlocal action
                    if rollout.episode.steps == 0:
                        actor.reset(rollout.observation, rollout.info)
                    if rollout.episode.steps % action_repeat == 0:
                        request = actor.act(rollout.observation, rollout.info)
                        action = _split_action_for_repeat(request, action_repeat)
                    return action

                def reached_time():
                    return hours is not None and elapsed + wrapped.elapsed_seconds >= hours * 3600

                ep_reset_options = dict(reset_options or {})
                if speed is not None:
                    ep_reset_options.setdefault("speed", float(speed))
                result = rollout.run(
                    choose,
                    seed=seed + i,
                    cap=cap,
                    label=tag,
                    options=ep_reset_options or None,
                    stop=reached_time if hours else None,
                )
                wrapped.finish_episode()
                if len(wrapped.saved_episodes) != i + 1:
                    raise ValueError("No recorded transitions; check reset_skip_frames and max_steps")
                used += math.ceil(result.steps / action_repeat)
                elapsed += wrapped.elapsed_seconds
                i += 1
                if (decisions and used >= decisions) or (hours and elapsed >= hours * 3600):
                    break
    finally:
        if owns_env:
            env.close()

    ds = wrapped.dataset
    measured = ds.info.get("measured_fps")
    if record_video and measured is not None and fps > 0:
        rel_err = abs(float(measured) - float(fps)) / float(fps)
        if rel_err > 0.20:
            _LOG.warning(
                "Collected dataset measured_fps=%.2f differs from requested fps=%d by %.0f%%; "
                "using real timestamps for dt conditioning.",
                float(measured),
                int(fps),
                rel_err * 100.0,
            )
    return ds
