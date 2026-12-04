"""Spaces and plugin for the CS2 environments (pixels + state; standard keyboard/mouse actions)."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _f():
    return gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32)


# Privileged bot positions are NOT here: they travel only in info["privileged"] (teacher only).
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {k: _f() for k in ("x", "y", "z", "pitch", "yaw", "health", "kills", "deaths", "bots_alive", "n_bots")}
        ),
    }
)

# No action_space: inherits STANDARD_ACTION_SPACE, driven by the host input driver.
plugin = plugin_from_manifest(MANIFEST, observation_space=OBSERVATION_SPACE, tasks=TASKS)
