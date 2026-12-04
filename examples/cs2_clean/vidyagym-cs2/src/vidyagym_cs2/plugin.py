"""Spaces and plugin for this environment."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Standard observation: "pixels" (the game window, captured by VidyaGym) + "state" (named game
# values from the bridge). Add extra custom observation keys (e.g. a Text combat log or card hand)
# when the game needs them.
# The pixels size comes from `frame` in vidyagym.yaml (or make(..., frame=...)).
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "x": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "y": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "z": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "yaw": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "pitch": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "health": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "armor": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "kills": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "deaths": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "headshots": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "ammo_clip": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "ammo_reserve": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "has_weapon": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "alive": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "map_loaded": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "playing": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                "bots": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
            }
        ),
    }
)

# Actions: omitted by default so this environment inherits VidyaGym's canonical
# `STANDARD_ACTION_SPACE` (physical keyboard keys + mouse buttons + discretized `yaw`/`pitch`),
# driven automatically by VidyaGym's built-in host input driver (`input.mode: host` in
# vidyagym.yaml). Set `input.active_controls` in vidyagym.yaml to the subset this game uses.
#
# Opt into a custom action space ONLY for turn-based/card/strategy/UI games (with
# `task.legal_actions(observation)` and `input.mode: bridge`) or headless/lockstep sims:
#   ACTION_SPACE = gym.spaces.Dict({"action": gym.spaces.Discrete(N)})
#   NOOP_ACTION = {"action": 0}
plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    tasks=TASKS,
)
