"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Every match setting (heroes, bot difficulty, spawns, items, skill build, which lanes and camps
exist) lives here and reaches the bridge through `reset_options`; the custom game builds what it
is sent.
"""

import random
from collections.abc import Mapping
from typing import Any

import numpy as np

from vidyagym import ResetResult, TaskResult, Transition

# Order ids (plugin.ACTION_SPACE["order"]); the game side is bridge/addon/.../addon_game_mode.lua.
NOOP, STOP, MOVE0, ATTACK0, CAST0 = 0, 1, 2, 10, 26
N_ORDERS = 30
DIRECTIONS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
UNIT_TYPES = {1: "melee creep", 2: "ranged creep", 3: "siege creep", 4: "hero", 5: "tower",
              6: "building", 7: "unit"}

SHADOW_FIEND = "npc_dota_hero_nevermore"
SF_ABILITIES = ("nevermore_shadowraze1", "nevermore_shadowraze2", "nevermore_shadowraze3", "nevermore_requiem")
SF_ABILITY_NAMES = ("Shadowraze (near)", "Shadowraze (medium)", "Shadowraze (far)", "Requiem of Souls")
# Shadowraze levels all three razes; Requiem unlocks at level 6, talents are left unspent.
SF_BUILD = (
    "nevermore_shadowraze1", "nevermore_necromastery", "nevermore_shadowraze1", "nevermore_necromastery",
    "nevermore_shadowraze1", "nevermore_requiem", "nevermore_shadowraze1", "nevermore_necromastery",
    "nevermore_necromastery", "nevermore_dark_lord", "nevermore_dark_lord", "nevermore_requiem",
    "nevermore_dark_lord", "nevermore_dark_lord",
)
# A usual 1v1 middle starting kit.
SF_ITEMS = ("item_tango", "item_flask", "item_faerie_fire", "item_branches", "item_branches", "item_branches")


class SfMid1v1:
    """Shadow Fiend (you, Radiant) against a Shadow Fiend bot (Dire) in the middle lane only.

    The usual 1v1 rules: win with `kills_to_win` kills or by destroying the enemy tier-1 middle
    tower; lose with `deaths_to_lose` deaths or your own tier-1 middle tower. Side lanes have no
    creeps and the jungle is empty, so the middle lane is the whole game.
    """

    id = "sf_mid_1v1"
    max_steps = 6000  # ten minutes at 10 Hz

    def __init__(
        self,
        hero: str = SHADOW_FIEND,
        opponent: str = SHADOW_FIEND,
        difficulty: str = "hard",
        kills_to_win: int = 2,
        deaths_to_lose: int = 2,
        spawn: tuple[float, float] = (-1900.0, -1700.0),
        enemy_spawn: tuple[float, float] = (900.0, 900.0),
        spawn_jitter: float = 150.0,
        abilities: tuple[str, ...] = SF_ABILITIES,
        build: tuple[str, ...] = SF_BUILD,
        items: tuple[str, ...] = SF_ITEMS,
        pregame_s: int = 3,
        remove_neutrals: bool = True,
        side_lanes: bool = False,
        auto_attack: bool = False,
    ):
        self.hero, self.opponent, self.difficulty = hero, opponent, difficulty
        self.kills_to_win, self.deaths_to_lose = kills_to_win, deaths_to_lose
        self.spawn, self.enemy_spawn, self.spawn_jitter = spawn, enemy_spawn, spawn_jitter
        self.abilities, self.build, self.items = tuple(abilities), tuple(build), tuple(items)
        self.pregame_s, self.remove_neutrals, self.side_lanes = pregame_s, remove_neutrals, side_lanes
        # Off: your hero only attacks when told to, so the no-op order really does nothing.
        self.auto_attack = auto_attack
        self.ability_names = SF_ABILITY_NAMES if self.abilities == SF_ABILITIES else self.abilities

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        # The seed moves both heroes' start points a little (same seed, same start).
        rng = random.Random(seed or 0)

        def jitter(xy: tuple[float, float]) -> list[float]:
            return [round(v + rng.uniform(-self.spawn_jitter, self.spawn_jitter)) for v in xy]

        self.options = {
            "hero": self.hero,
            "opponent": self.opponent,
            "difficulty": self.difficulty,
            "spawn": jitter(self.spawn),
            "enemy_spawn": jitter(self.enemy_spawn),
            "abilities": list(self.abilities),
            "build": list(self.build),
            "items": list(self.items),
            "pregame_s": self.pregame_s,
            "remove_neutrals": self.remove_neutrals,
            "side_lanes": self.side_lanes,
            "auto_attack": self.auto_attack,
        }
        return self.options

    def begin(self, initial: ResetResult) -> None:
        self.previous = dict(initial.observation["state"])

    # ---------------------------------------------------------------------------------------
    def legal_actions(self, observation: Mapping[str, Any]) -> dict[str, tuple[dict[str, int], str]]:
        """Every order a player could give now: one click or one hotkey each."""

        state = observation["state"]
        moves: dict[str, tuple[dict[str, int], str]] = {"noop": ({"order": NOOP}, "keep doing the current order")}
        if not int(state["alive"]):
            return moves
        moves["stop"] = ({"order": STOP}, "stop")
        for i, name in enumerate(DIRECTIONS):
            moves[f"move_{name}"] = ({"order": MOVE0 + i}, f"move 300 units {name}")
        units = np.asarray(state["units"])
        for k in range(int(state["unit_count"])):
            team, kind, dx, dy, hp, max_hp, attackable = units[k]
            if attackable:
                side = "deny" if team == 1 else "attack"
                label = f"{side} {UNIT_TYPES.get(int(kind), 'unit')} {k} ({hp:.0f}/{max_hp:.0f} hp, {dx:+.0f},{dy:+.0f})"
                moves[f"attack_{k}"] = ({"order": ATTACK0 + k}, label)
        levels, cooldowns = np.asarray(state["ability_levels"]), np.asarray(state["ability_cooldowns"])
        for i, name in enumerate(self.ability_names):
            if levels[i] > 0 and cooldowns[i] <= 0:
                moves[f"cast_{i + 1}"] = ({"order": CAST0 + i}, f"cast {name}")
        return moves

    def describe(self, state: Any) -> str:
        if not int(state["alive"]):
            me = f"You are dead, respawning in {float(state['respawn_s']):.0f}s."
        else:
            me = (f"You: level {int(state['level'])}, {float(state['hp']):.0f}/{float(state['max_hp']):.0f} hp, "
                  f"{float(state['mana']):.0f}/{float(state['max_mana']):.0f} mana, {int(state['souls'])} souls, "
                  f"at ({float(state['x']):.0f}, {float(state['y']):.0f}) facing {float(state['facing']):.0f} deg.")
        ready = [name for name, lv, cd in zip(self.ability_names, state["ability_levels"], state["ability_cooldowns"])
                 if lv > 0 and cd <= 0]
        if int(state["enemy_visible"]):
            enemy = (f"Enemy: level {int(state['enemy_level'])}, {float(state['enemy_hp']):.0f}/"
                     f"{float(state['enemy_max_hp']):.0f} hp at ({float(state['enemy_x']):.0f}, {float(state['enemy_y']):.0f}).")
        else:
            enemy = f"Enemy: level {int(state['enemy_level'])}, not visible{'' if int(state['enemy_alive']) else ' (dead)'}."
        units = np.asarray(state["units"])
        rows = []
        for k in range(min(int(state["unit_count"]), 8)):
            team, kind, dx, dy, hp, max_hp, attackable = units[k]
            rows.append(f"{k}:{'ally' if team == 1 else 'enemy'} {UNIT_TYPES.get(int(kind), 'unit')} "
                        f"{hp:.0f}/{max_hp:.0f} at {dx:+.0f},{dy:+.0f}{' *' if attackable else ''}")
        return " ".join([
            f"Time {float(state['game_time']):.0f}s.", me,
            f"Score: {int(state['kills'])} kills, {int(state['deaths'])} deaths, "
            f"{int(state['last_hits'])} last hits, {int(state['denies'])} denies.",
            f"Ready: {', '.join(ready) or 'nothing'}.", enemy,
            f"Towers: yours {float(state['tower_hp']):.0f}, theirs {float(state['enemy_tower_hp']):.0f}.",
            "Nearby (* attackable): " + ("; ".join(rows) or "none") + ".",
        ])

    # ---------------------------------------------------------------------------------------
    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        before, self.previous = self.previous, dict(state)
        delta = {k: float(state[k]) - float(before[k]) for k in
                 ("last_hits", "denies", "kills", "deaths", "enemy_kills", "enemy_deaths")}

        # Health traded with the enemy hero, as fractions of max HP; only while both readings
        # are real (alive, and the enemy visible), so fog and respawns earn nothing.
        harass = 0.0
        if all(int(s["enemy_visible"]) and int(s["enemy_alive"]) for s in (state, before)) and float(state["enemy_max_hp"]) > 0:
            harass = max(0.0, float(before["enemy_hp"]) - float(state["enemy_hp"])) / float(state["enemy_max_hp"])
        hurt = 0.0
        if int(state["alive"]) and int(before["alive"]) and float(state["max_hp"]) > 0:
            hurt = max(0.0, float(before["hp"]) - float(state["hp"])) / float(state["max_hp"])

        def tower_loss(prefix: str) -> float:
            hp0, hp1 = float(before[f"{prefix}tower_hp"]), float(state[f"{prefix}tower_hp"])
            top = max(float(state[f"{prefix}tower_max_hp"]), float(before[f"{prefix}tower_max_hp"]), 1.0)
            return max(0.0, hp0 - hp1) / top

        def tower_down(prefix: str, kind: str) -> bool:
            named = any(e.kind == kind and "tower1_mid" in str((e.payload or {}).get("name", ""))
                        for e in transition.events)
            return named or (float(before[f"{prefix}tower_hp"]) > 0 >= float(state[f"{prefix}tower_hp"]))

        enemy_tower_down = tower_down("enemy_", "tower_destroyed")
        own_tower_down = tower_down("", "tower_lost")
        kills, deaths = int(state["kills"]), int(state["deaths"])
        success = kills >= self.kills_to_win or enemy_tower_down
        failed = not success and (deaths >= self.deaths_to_lose or own_tower_down)

        progress = 1.0 if success else min(0.99, max(
            kills / self.kills_to_win,
            1.0 - float(state["enemy_tower_hp"]) / max(float(state["enemy_tower_max_hp"]), 1.0),
        ))
        return TaskResult(
            reward_terms={
                "last_hits": 0.25 * max(0.0, delta["last_hits"]),
                "denies": 0.1 * max(0.0, delta["denies"]),
                "harass": 1.0 * harass,
                "hurt": -1.0 * hurt,
                "kills": 3.0 * max(0.0, delta["kills"]),
                "deaths": -3.0 * max(0.0, delta["deaths"]),
                "enemy_tower": 3.0 * tower_loss("enemy_"),
                "own_tower": -3.0 * tower_loss(""),
                "success": 10.0 if success else 0.0,
                "failure": -10.0 if failed else 0.0,
            },
            terminated=success or failed,
            reason="success" if success else ("failure" if failed else None),
            metrics={"last_hits": float(state["last_hits"]), "denies": float(state["denies"]),
                     "kills": float(kills), "deaths": float(deaths), "level": float(state["level"])},
            progress=progress,
            success=success,
        )


TASKS = {"sf_mid_1v1": SfMid1v1}
