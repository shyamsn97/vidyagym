"""Spaces and plugin for the CS2 aim environment (standard keyboard + yaw/pitch actions)."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _f():
    return gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32)


STATE_KEYS = ("x", "y", "z", "yaw", "pitch", "health", "ammo", "kills", "deaths", "elapsed", "bots",
              "map_loaded", "gsi_age_ms")

OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(160, 160, 3), dtype=np.uint8),
        "state": gym.spaces.Dict({k: _f() for k in STATE_KEYS}),
    }
)

# No action_space: inherits VidyaGym's STANDARD_ACTION_SPACE, driven by the host input driver.
plugin = plugin_from_manifest(MANIFEST, observation_space=OBSERVATION_SPACE, tasks=TASKS)
