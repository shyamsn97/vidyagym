"""Spaces and plugin for this environment."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Standard observation: "pixels" (the game window, captured by VidyaGym) + "state" (named game
# values from the bridge).
# The pixels size comes from `frame` in vidyagym.yaml (or make(..., frame=...)).
def _scalar(low: float, high: float) -> gym.spaces.Box:
    return gym.spaces.Box(low, high, shape=(), dtype=np.float32)


# Standard observation: "pixels" (the game window, captured by VidyaGym) + "state" (the player,
# read by the bridge every client tick). The pixels size comes from `frame` in vidyagym.yaml (or
# make(..., frame=...)).
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                # Feet position in blocks.
                "x": _scalar(-3.0e7, 3.0e7),
                "y": _scalar(-2048.0, 2048.0),
                "z": _scalar(-3.0e7, 3.0e7),
                # Velocity in blocks per second.
                "vx": _scalar(-1000.0, 1000.0),
                "vy": _scalar(-1000.0, 1000.0),
                "vz": _scalar(-1000.0, 1000.0),
                # Degrees: yaw -180..180 (0 = +z, -90 = +x), pitch -90 (up) .. 90 (down).
                "yaw": _scalar(-180.0, 180.0),
                "pitch": _scalar(-90.0, 90.0),
                "on_ground": gym.spaces.Discrete(2),
                "sprinting": gym.spaces.Discrete(2),
                "health": _scalar(0.0, 1024.0),
            }
        ),
    }
)

# Keyboard keys held for the whole step, plus the camera turn applied once per step (degrees).
# make() turns yaw and pitch into Discrete choices (vidyagym.yaml `actions:` or make(actions=...)).
KEYS = ("forward", "back", "left", "right", "jump", "sprint", "sneak")
ACTION_SPACE = gym.spaces.Dict(
    {
        **{key: gym.spaces.Discrete(2) for key in KEYS},
        "yaw": gym.spaces.Box(-30.0, 30.0, shape=(), dtype=np.float32),
        "pitch": gym.spaces.Box(-15.0, 15.0, shape=(), dtype=np.float32),
    }
)
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {**{key: 0 for key in KEYS}, "yaw": 0.0, "pitch": 0.0}
# Latency probe: a 30 degree turn moves the whole view on the next frame.
PROBE_ACTION = {**NOOP_ACTION, "yaw": 30.0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
    probe_action=PROBE_ACTION,
    probe_region=(0, 128, 0, 128),
)
