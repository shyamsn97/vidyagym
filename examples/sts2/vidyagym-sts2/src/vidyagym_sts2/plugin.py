"""Spaces and plugin for the Slay the Spire 2 environment."""

import string
from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Layout limits; the bridge (bridge/mod/Game.cs) sends rows of exactly these sizes.
MAX_HAND, MAX_ENEMIES, MAX_POWERS, MAX_POTIONS, MAX_CHOICES, MAX_ORBS = 10, 6, 12, 5, 40, 10
ID_HIGH = 4096  # card, monster, power, potion and orb ids are 1 + rank in catalog.py (0 = empty slot)


class _Summary(gym.spaces.Text):
    """Printable text; a stable repr keeps the generated docs reproducible."""

    def __repr__(self) -> str:
        return f"Text(<= {self.max_length} printable characters)"


def _n(high: int) -> gym.spaces.Discrete:
    return gym.spaces.Discrete(high + 1)


def _rows(shape: tuple[int, ...], low: int, high: int) -> gym.spaces.Box:
    return gym.spaces.Box(low, high, shape=shape, dtype=np.int32)


# "pixels" is the game window (captured by VidyaGym); "state" is what the bridge reads from the fight.
# phase: 0 loading, 1 your turn (input accepted), 2 resolving / enemy turn, 3 card choice open,
#        4 won, 5 lost.
# hand rows:    [card id, energy cost (-1 = X), star cost (-1 none, 99 = X), upgrades, playable,
#                target type (0 none, 1 self, 2 one enemy, 3 all enemies, 4 random enemy, ...), card type
#                (1 attack, 2 skill, 3 power, 4 status, 5 curse, 6 quest)]
# enemy rows:   [monster id, hp, max hp, block, targetable, intent (0 none, 1 attack, 2 buff,
#                3 debuff, 4 strong debuff, 5 defend, 6 escape, 7 heal, 8 hidden, 9 summon, 10 sleep,
#                11 stun, 12 status card, 13 card debuff, 14 death blow, 15 unknown),
#                damage per hit, hits]
# power rows:   [power id, amount]; potion rows: [potion id, usable now, needs an enemy target]
# choice rows:  [card id, upgrades, selected] while a card choice is open (phase 3).
# orb rows:     [orb id, passive value, evoke value], oldest first (Defect); osty_*: the
#               Necrobinder's companion (0 when absent).
# enemy_hp / enemy_max_hp: totals over every enemy seen this fight (summons add max HP; a dead
#               enemy counts 0 HP even after it leaves the field).
# summary:      the same in words, read from the game (card text, intent labels, power names).
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "phase": gym.spaces.Discrete(6),
                "round": _n(999),
                "hp": _n(9999),
                "max_hp": _n(9999),
                "block": _n(9999),
                "energy": _n(99),
                "max_energy": _n(99),
                "stars": _n(999),
                "draw_count": _n(999),
                "discard_count": _n(999),
                "exhaust_count": _n(999),
                "hand_count": _n(MAX_HAND),
                "enemy_count": _n(MAX_ENEMIES),
                "enemy_hp": _n(99999),
                "enemy_max_hp": _n(99999),
                "hand": _rows((MAX_HAND, 7), -1, ID_HIGH),
                "enemies": _rows((MAX_ENEMIES, 8), 0, 99999),
                "player_powers": _rows((MAX_POWERS, 2), -9999, 9999),
                "enemy_powers": _rows((MAX_ENEMIES, MAX_POWERS, 2), -9999, 9999),
                "potions": _rows((MAX_POTIONS, 3), 0, ID_HIGH),
                "potion_slots": _n(MAX_POTIONS),
                "orbs": _rows((MAX_ORBS, 3), 0, 9999),
                "orb_slots": _n(MAX_ORBS),
                "osty_hp": _n(9999),
                "osty_max_hp": _n(9999),
                "choice": _rows((MAX_CHOICES, 3), 0, ID_HIGH),
                "choice_count": _n(MAX_CHOICES),
                "choice_min": _n(MAX_CHOICES),
                "choice_max": _n(MAX_CHOICES),
                "choice_selected": _n(MAX_CHOICES),
                "won": gym.spaces.Discrete(2),
                "lost": gym.spaces.Discrete(2),
                "summary": _Summary(max_length=4096, min_length=0, charset=string.printable),
            }
        ),
    }
)

# One decision per step, through the player's own input path. `index` is the hand position (play),
# potion slot (potion) or choice option (choose); `target` is the enemy position for cards and
# potions that target one enemy. The task's legal_actions() lists the legal ones each step.
ACTION_KINDS = ("noop", "play", "end_turn", "potion", "choose", "confirm", "skip")
ACTION_SPACE = gym.spaces.Dict(
    {
        "kind": gym.spaces.Discrete(len(ACTION_KINDS)),
        "index": gym.spaces.Discrete(MAX_CHOICES),
        "target": gym.spaces.Discrete(MAX_ENEMIES),
    }
)
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {"kind": 0, "index": 0, "target": 0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
