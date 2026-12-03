"""Spaces and plugin for this environment."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _f(low=-np.inf, high=np.inf):
    return gym.spaces.Box(low, high, shape=(), dtype=np.float32)


# "pixels" is captured by VidyaGym (size from `frame` in vidyagym.yaml); "state" is what the
# bridge reads from CS2 Game State Integration. Actions: the standard keyboard/mouse space.
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                k: _f()
                for k in (
                    "x", "y", "z", "yaw", "pitch", "fwd_x", "fwd_y", "fwd_z",
                    "health", "alive", "ammo_clip", "ammo_reserve", "kills", "deaths",
                    "headshots", "armor", "elapsed_s", "bots", "live", "round_live",
                )
            }
        ),
    }
)

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    tasks=TASKS,
)
