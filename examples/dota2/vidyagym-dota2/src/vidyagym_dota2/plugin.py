"""Spaces and plugin for the Dota 2 environment."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import N_ORDERS, TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Layout limits; bridge/server.py (decode_state) sends exactly these keys and shapes.
MAX_UNITS = 16
UNIT_FIELDS = 7


def _box(low: float, high: float, shape: tuple[int, ...] = ()) -> gym.spaces.Box:
    return gym.spaces.Box(low, high, shape=shape, dtype=np.float32)


# "pixels" is the game window (captured by VidyaGym; the camera is locked on your hero).
# "state" is read by the custom game's script from the Radiant side, fog of war respected:
#   phase:        game rules state (8 pre-game, 10 game in progress)
#   game_time:    Dota clock in seconds (0 at the horn)
#   x, y, facing: your hero on the map (world units; facing in degrees, 0 = east, 90 = north)
#   souls:        Necromastery stacks; respawn_s: seconds until respawn when dead
#   ability_levels / ability_cooldowns: the four castable abilities, in cast-order slots 26..29
#   enemy_*:      the bot hero; position, HP and mana are 0 while it is not visible
#                 (enemy_visible = 0); level and scores are always shown, as on the scoreboard
#   units:        up to 16 visible units within 1600 of your hero, nearest first, rows of
#                 [team (1 ally, 2 enemy), type (1 melee creep, 2 ranged creep, 3 siege,
#                  4 hero, 5 tower, 6 other building, 7 other), dx, dy, hp, max hp,
#                  attackable (enemy, or ally creep under half HP to deny)]; empty rows are 0.
#                 Attack order 10 + k targets row k.
#   tower_*:      the two tier-1 middle towers (hp 0 and max 1 once destroyed)
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "phase": gym.spaces.Discrete(13),
                "game_time": _box(-300, 7200),
                "alive": gym.spaces.Discrete(2),
                "x": _box(-10000, 10000),
                "y": _box(-10000, 10000),
                "facing": _box(-180, 180),
                "hp": _box(0, 20000),
                "max_hp": _box(0, 20000),
                "mana": _box(0, 10000),
                "max_mana": _box(0, 10000),
                "level": gym.spaces.Discrete(31),
                "gold": _box(0, 100000),
                "last_hits": _box(0, 5000),
                "denies": _box(0, 5000),
                "kills": _box(0, 500),
                "deaths": _box(0, 500),
                "respawn_s": _box(0, 300),
                "souls": _box(0, 100),
                "damage": _box(0, 5000),
                "move_speed": _box(0, 1000),
                "ability_levels": _box(0, 10, (4,)),
                "ability_cooldowns": _box(0, 600, (4,)),
                "enemy_visible": gym.spaces.Discrete(2),
                "enemy_alive": gym.spaces.Discrete(2),
                "enemy_x": _box(-10000, 10000),
                "enemy_y": _box(-10000, 10000),
                "enemy_hp": _box(0, 20000),
                "enemy_max_hp": _box(0, 20000),
                "enemy_mana": _box(0, 10000),
                "enemy_max_mana": _box(0, 10000),
                "enemy_level": gym.spaces.Discrete(31),
                "enemy_kills": _box(0, 500),
                "enemy_deaths": _box(0, 500),
                "enemy_last_hits": _box(0, 5000),
                "enemy_denies": _box(0, 5000),
                "units": _box(-20000, 20000, (MAX_UNITS, UNIT_FIELDS)),
                "unit_count": gym.spaces.Discrete(MAX_UNITS + 1),
                "tower_hp": _box(0, 20000),
                "tower_max_hp": _box(0, 20000),
                "enemy_tower_hp": _box(0, 20000),
                "enemy_tower_max_hp": _box(0, 20000),
            }
        ),
    }
)

# One unit order per step, through the game's own order system (what a right-click or a hotkey
# issues): 0 nothing new (the hero keeps doing what it was doing), 1 stop, 2..9 move 300 units
# north, north-east, east, south-east, south, south-west, west, north-west, 10..25 attack the
# unit in row 0..15 of state["units"], 26..29 cast ability slot 1..4 (Shadowraze near, medium,
# far, Requiem of Souls for Shadow Fiend). The task's legal_actions lists the ones that apply.
ACTION_SPACE = gym.spaces.Dict({"order": gym.spaces.Discrete(N_ORDERS)})
NOOP_ACTION = {"order": 0}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
