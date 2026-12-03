"""Spaces and plugin for the CS2 environment (standard keyboard + yaw/pitch host input)."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _box() -> gym.spaces.Box:
    return gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32)


STATE_KEYS = ("x", "y", "z", "pitch", "yaw", "health", "armor", "kills", "deaths",
              "ammo_clip", "ammo_reserve", "elapsed")
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                **{k: _box() for k in STATE_KEYS},
                "alive": gym.spaces.Discrete(2),
                "bots": gym.spaces.Discrete(256),
                "bots_alive": gym.spaces.Discrete(256),
                "slots_ok": gym.spaces.Discrete(2),
                "map_ok": gym.spaces.Discrete(2),
            }
        ),
    }
)

# Actions: omitted, so the canonical STANDARD_ACTION_SPACE + host input driver is used.
plugin = plugin_from_manifest(MANIFEST, observation_space=OBSERVATION_SPACE, tasks=TASKS)
