"""Tasks: aim training on aim_botz. Every scenario constant lives here and is sent on reset."""

import math
import random
from typing import Any

from vidyagym import TaskResult, Transition

# Server rules for an aim range: nothing shoots back, bots stand still and respawn on death.
RANGE_CVARS = {
    "sv_cheats": 1,
    "mp_respawn_on_death_t": 1,
    "mp_respawn_on_death_ct": 1,
    "mp_ignore_round_win_conditions": 1,
    "mp_freezetime": 0,
    "mp_warmuptime": 0,
    "mp_roundtime": 60,
    "sv_infinite_ammo": 1,
    "bot_stop": 1,
    "mp_teammates_are_enemies": 1,
    "bot_dont_shoot": 1,
    "bot_difficulty": 0,
}


class AimBotz:
    id = "aim_botz"
    kill_reward = 1.0
    episode_seconds = 30.0
    max_steps = 300  # episode_seconds * timing.step_hz

    eye_height = 64.0
    arc_deg = 28.0
    distance = (450.0, 850.0)  # ground distance from the player to each bot, game units

    def __init__(self, bots: int = 8, bot_team: str = "any", weapon: str = "weapon_ak47",
                 spawn: tuple[float, float, float] = (0.0, 0.0, 64.0),
                 angles: tuple[float, float] = (0.0, 0.0)):
        self.bots, self.bot_team, self.weapon = bots, bot_team, weapon
        self.spawn, self.angles = spawn, angles

    def make_slots(self, seed: int | None) -> list[list[float]]:
        """Aim angles (pitch, yaw) from the spawn at which each bot is stood on the floor.
        Spread across a wide arc in front of the player at varied ground distances."""
        rng = random.Random(seed or 0)
        arc = 2 * self.arc_deg
        slots = []
        for i in range(self.bots):
            yaw = -self.arc_deg + arc * (i + rng.uniform(0.15, 0.85)) / self.bots
            dist = rng.uniform(*self.distance)
            pitch = math.degrees(math.atan2(self.eye_height, dist))
            slots.append([round(pitch, 2), round(self.angles[1] + yaw, 2)])
        return slots

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "map": "aim_botz",
            "cvars": dict(RANGE_CVARS),
            "bots": {"count": self.bots, "team": self.bot_team},
            "loadout": {"give": [self.weapon], "use": self.weapon},
            "placements": {"slots": self.make_slots(seed), "replace_after_s": [1.0, 2.5]},
            "spawn": {"origin": list(self.spawn), "angles": list(self.angles)},
        }

    def start_matches(self, state: Any) -> bool | str:
        if not int(state["map_ok"]):
            return "wrong map loaded"
        if not int(state["alive"]):
            return "player is not alive"
        if int(state["bots"]) < self.bots:
            return f"only {int(state['bots'])}/{self.bots} bots spawned"
        if int(state["bots_alive"]) < self.bots:
            return f"only {int(state['bots_alive'])}/{self.bots} bots alive on their slots"
        if not int(state["slots_ok"]):
            return "bot placement not confirmed"
        return True

    def begin(self, initial) -> None:
        self.kills = 0

    def describe(self, state: Any) -> str:
        return (f"Aim range aim_botz. pos=({state['x']:.0f},{state['y']:.0f},{state['z']:.0f}) "
                f"aim pitch={state['pitch']:.1f} yaw={state['yaw']:.1f}; health={state['health']:.0f}; "
                f"ammo={state['ammo_clip']:.0f}/{state['ammo_reserve']:.0f}; kills={int(state['kills'])}; "
                f"{int(state['bots'])} stationary bots respawn after each kill; t={state['elapsed']:.1f}s")

    def evaluate(self, transition: Transition) -> TaskResult:
        n = sum(1 for e in transition.events if e.kind == "kill")
        self.kills += n
        dead = any(e.kind == "death" for e in transition.events)
        return TaskResult(
            reward_terms={"kills": self.kill_reward * n},
            terminated=dead,
            reason="player_died" if dead else None,
            metrics={"kills": self.kills},
            progress=min(self.kills / 10.0, 1.0),
            success=False,
        )


TASKS = {"aim_botz": AimBotz}
