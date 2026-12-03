"""Spaces and plugin for the Slay the Spire 2 boss environment (turn-based: custom action space)."""

import string
from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

BIG = 1_000_000


def _scalar(lo: int = 0, hi: int = BIG):
    return gym.spaces.Box(lo, hi, shape=(), dtype=np.int32)


def _grid(*shape: int, lo: int = -BIG, hi: int = BIG):
    return gym.spaces.Box(lo, hi, shape=shape, dtype=np.int32)


_STATE = {
    # phase: 0 loading, 1 your turn, 2 resolving, 3 card choice, 4 won, 5 lost
    "phase": gym.spaces.Discrete(6),
    "round": _scalar(), "hp": _scalar(), "max_hp": _scalar(), "block": _scalar(),
    "energy": _scalar(), "max_energy": _scalar(), "stars": _scalar(),
    "draw_count": _scalar(), "discard_count": _scalar(), "exhaust_count": _scalar(),
    "hand_count": _scalar(), "enemy_count": _scalar(), "enemy_hp": _scalar(), "enemy_max_hp": _scalar(),
    # hand rows: card, cost(-1=X), stars, upgrades, playable, target type, card type
    "hand": _grid(10, 7),
    # enemy rows: monster, hp, max_hp, block, hittable, intent type, damage, hits
    "enemies": _grid(6, 8),
    "player_powers": _grid(12, 2),
    "enemy_powers": _grid(6, 12, 2),
    # potion rows: potion, usable, needs target
    "potions": _grid(5, 3),
    "potion_slots": _scalar(),
    "orbs": _grid(10, 3), "orb_slots": _scalar(),
    "osty_hp": _scalar(), "osty_max_hp": _scalar(),
    # choice rows: card, upgrades, selected
    "choice": _grid(40, 3),
    "choice_count": _scalar(), "choice_min": _scalar(), "choice_max": _scalar(), "choice_selected": _scalar(),
    "won": gym.spaces.Discrete(2), "lost": gym.spaces.Discrete(2),
    "summary": gym.spaces.Text(max_length=4000, charset=string.printable.replace("\x0b", "").replace("\x0c", "")),
}

OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(_STATE),
    }
)

# kind: 0 noop, 1 play card (index=hand slot, target=enemy slot), 2 end turn, 3 use potion (index=slot,
# target=enemy), 4 choose option, 5 confirm choice, 6 skip choice.
ACTION_SPACE = gym.spaces.Dict(
    {"kind": gym.spaces.Discrete(7), "index": gym.spaces.Discrete(40), "target": gym.spaces.Discrete(6)}
)
NOOP_ACTION = {"kind": 0, "index": 0, "target": 0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    noop_action=NOOP_ACTION,
    tasks=TASKS,
)
