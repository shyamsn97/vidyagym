"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Every task constant (map, bot rules, weapon, spawn, reward weights) lives here and reaches the
bridge through `reset_options`. The bridge only executes engine commands.
"""

from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

# Aim Botz (CS2 workshop map): flat open arena, native respawning bot targets.
WORKSHOP_ID = "3070244462"
MAP_NAME = "aim_botz"

# Console variables applied on every reset (Source 2 cvars; the map enables sv_cheats itself).
CVARS = {
    "sv_cheats": 1,
    "mp_freezetime": 0,
    "mp_warmup_end": "",
    "mp_roundtime": 60,
    "mp_roundtime_defuse": 60,
    "mp_ignore_round_win_conditions": 1,
    "mp_respawn_on_death_t": 1,
    "mp_respawn_on_death_ct": 1,
    "mp_respawn_immunity_time": 0,
    "mp_buytime": 0,
    "sv_infinite_ammo": 1,
    "bot_stop": 1,  # stationary targets
    "bot_dont_shoot": 1,
    "bot_difficulty": 2,
    "weapon_accuracy_nospread": 1,  # shots land on the crosshair
    "weapon_recoil_scale": 0,
}
SPAWN = {"pos": [900.0, 0.0, 64.03125], "ang": [4.0, 11.0]}  # open ground in front of the bots
WEAPON = "weapon_ak47"  # matches aim_botz default cleanly with sv_infinite_ammo 2
MIN_BOTS = 4


class Aim:
    id = "aim"

    def __init__(
        self,
        episode_s: float = 30.0,
        step_hz: float = 4.0,
        kill_reward: float = 1.0,
        damage_shaping: float = 0.5,  # reward per 100 hp of damage dealt (bounded by the cap)
        shaping_cap: float = 2.0,  # total per episode; less than one success bonus
        success_kills: int = 5,
        success_bonus: float = 5.0,
        shot_cost: float = 0.0,  # do not penalize firing in an aim trainer
        ammo_cost_cap: float = 0.0,
    ):
        self.shot_cost = shot_cost
        self.ammo_cost_cap = ammo_cost_cap
        self.episode_s = episode_s
        self.kill_reward = kill_reward
        self.damage_shaping = damage_shaping
        self.shaping_cap = shaping_cap
        self.success_kills = success_kills
        self.success_bonus = success_bonus
        # Safety bound; the real episode limit is the game-time clock (elapsed_s).
        self.max_steps = int(episode_s * step_hz * 1.5)

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "workshop_id": WORKSHOP_ID,
            "map": MAP_NAME,
            "cvars": dict(CVARS),
            "commands": [],
            "weapon": WEAPON,
            "spawn": {"pos": list(SPAWN["pos"]), "ang": list(SPAWN["ang"])},
            "restart_round": True,
            "min_bots": MIN_BOTS,
        }

    def start_matches(self, state: Any) -> bool | str:
        if not int(state["alive"]) or float(state["health"]) <= 0:
            return "player is not alive"
        if int(state["bots"]) < MIN_BOTS:
            return f"only {int(state['bots'])} bots present (need {MIN_BOTS})"
        if int(state["kills"]) != 0:
            return "kill counter not reset"
        return True

    def begin(self, initial: ResetResult) -> None:
        s = initial.observation["state"]
        self.kills = int(s["kills"])
        self.damage = float(s["damage_dealt"])
        self.shaped = 0.0
        self.clip = float(s["ammo_clip"])
        self.ammo_cost = 0.0

    def describe(self, state: Any) -> str:
        return (
            f"Aim Botz arena. Time {float(state['elapsed_s']):.1f}/{self.episode_s:.0f}s. "
            f"Kills {int(state['kills'])}, damage dealt {float(state['damage_dealt']):.0f}, "
            f"health {float(state['health']):.0f}, ammo {float(state['ammo_clip']):.0f}. "
            f"Aim pitch {float(state['pitch']):.1f} yaw {float(state['yaw']):.1f}. "
            f"Bots in match: {int(state['bots'])}."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        s = transition.observation["state"]
        kills = int(s["kills"])
        new_kills = max(0, kills - self.kills)
        self.kills = max(self.kills, kills)
        dmg = float(s["damage_dealt"])
        gained = max(0.0, dmg - self.damage)
        self.damage = max(self.damage, dmg)
        shaping = min(gained / 100.0 * self.damage_shaping, self.shaping_cap - self.shaped)
        shaping = max(0.0, shaping)
        self.shaped += shaping
        clip = float(s["ammo_clip"])
        fired = max(0.0, self.clip - clip) if float(s["health"]) > 0 else 0.0
        self.clip = clip
        cost = min(fired * self.shot_cost, self.ammo_cost_cap - self.ammo_cost)
        self.ammo_cost += cost
        success = self.kills >= self.success_kills
        time_up = float(s["elapsed_s"]) >= self.episode_s
        return TaskResult(
            reward_terms={
                "kill": self.kill_reward * new_kills,
                "damage": shaping,
                "ammo": -cost,
                "success": self.success_bonus if success and self.kills - new_kills < self.success_kills else 0.0,
            },
            terminated=time_up,
            reason="time_up" if time_up else None,
            metrics={"kills": float(self.kills), "damage": self.damage},
            progress=1.0 if success else min(self.kills / self.success_kills, 0.99),
            success=success,
        )


TASKS = {"aim": Aim}
