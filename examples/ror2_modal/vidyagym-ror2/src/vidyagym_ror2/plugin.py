"""Spaces and plugin for Risk of Rain 2 (STANDARD_ACTION_SPACE via host input)."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _f():
    return gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32)


def _v(n):
    return gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)


SCALARS = (
    "x y z yaw pitch vx vy vz health max_health shield level alive grounded money kills "
    "damage_dealt damage_taken enemies nearest_enemy stage_clear_count run_time items"
).split()

OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {**{k: _f() for k in SCALARS}, "skill_stock": _v(4), "skill_cooldown": _v(4)}
        ),
    }
)

plugin = plugin_from_manifest(MANIFEST, observation_space=OBSERVATION_SPACE, tasks=TASKS)
