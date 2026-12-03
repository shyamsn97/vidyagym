"""Spaces and plugin for this environment."""

import string
from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import ENEMY_SLOTS, GEM_SLOTS, MAX_CHOICES, TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"


def _scalar(low: float = -np.inf, high: float = np.inf) -> gym.spaces.Box:
    return gym.spaces.Box(low, high, shape=(), dtype=np.float32)


# Standard observation: "pixels" (the game window, captured by VidyaGym) + "state" (named game
# values from the bridge) + "choices" (the level-up options as text, empty otherwise).
# The pixels size comes from `frame` in vidyagym.yaml (or make(..., frame=...)).
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "survived_s": _scalar(0.0),  # stage clock, seconds
                "time_limit_s": _scalar(0.0),  # the stage's own clear time (1800 for Mad Forest)
                "hp": _scalar(),
                "max_hp": _scalar(0.0),
                "level": _scalar(0.0),
                "xp_frac": _scalar(0.0, 1.0),  # progress to the next level
                "kills": _scalar(0.0),
                "gold": _scalar(),
                "x": _scalar(),  # player position, world units
                "y": _scalar(),
                "dead": gym.spaces.Discrete(2),
                # 0 playing, 1 level-up screen, 2 other menu (chest, item), 3 game over, 4 no run
                "menu": gym.spaces.Discrete(5),
                "num_choices": gym.spaces.Discrete(MAX_CHOICES + 1),
                "enemy_count": _scalar(0.0),
                # nearest enemies / experience gems relative to the player: [dx, dy, present]
                "enemies": gym.spaces.Box(-np.inf, np.inf, shape=(ENEMY_SLOTS, 3), dtype=np.float32),
                "gems": gym.spaces.Box(-np.inf, np.inf, shape=(GEM_SLOTS, 3), dtype=np.float32),
            }
        ),
        "choices": gym.spaces.Text(max_length=1024, min_length=0, charset=string.printable),
    }
)

# Held arrow keys (opposite keys cancel, diagonals are normalised by the game), and `pick`, which
# chooses level-up option 1..4 while the level-up screen is open (0 = no choice).
ACTION_SPACE = gym.spaces.Dict(
    {
        "up": gym.spaces.Discrete(2),
        "down": gym.spaces.Discrete(2),
        "left": gym.spaces.Discrete(2),
        "right": gym.spaces.Discrete(2),
        "pick": gym.spaces.Discrete(MAX_CHOICES + 1),
    }
)
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {"up": 0, "down": 0, "left": 0, "right": 0, "pick": 0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
