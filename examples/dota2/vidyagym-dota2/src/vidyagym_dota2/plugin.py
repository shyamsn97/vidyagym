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
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                # TODO: the values the bridge sends in "state"
                "x": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
            }
        ),
    }
)

# TODO: the actions the bridge accepts (skill vidyagym-author-adapter-plugin, "Actions").
# Camera games: a Discrete(2) per key, plus scalar Boxes for yaw/pitch in degrees per step, e.g.
#   "yaw": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32)
# make() turns each scalar Box into a Discrete choice of values (vidyagym.yaml `actions:`).
# Pointer or UI games: named actions, listed by the task's legal_actions(observation).
ACTION_SPACE = gym.spaces.Dict({"move": gym.spaces.Discrete(3)})
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {"move": 0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
