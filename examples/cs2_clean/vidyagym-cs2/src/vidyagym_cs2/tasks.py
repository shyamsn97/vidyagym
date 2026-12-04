"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Aim Botz aim training: the player stands on the flat arena floor, a row of stationary,
instantly-respawning bots stands in front of the starting view, and the agent must aim and kill as
many as it can before the episode time limit.
"""

from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

STEP_HZ = 4


class Aimbotz:
    id = "aimbotz"
    episode_seconds = 30
    max_steps = episode_seconds * STEP_HZ

    def __init__(
        self,
        num_bots: int = 5,
        target_kills: int = 5,
        weapon: str = "weapon_ak47",
        bot_team: str = "t",
        kill_reward: float = 1.0,
        headshot_bonus: float = 0.25,
        shot_shaping: float = 0.005,
        shot_shaping_cap: float = 0.2,
        success_bonus: float = 2.0,
    ):
        self.num_bots = num_bots
        self.target_kills = target_kills
        self.weapon = weapon
        self.bot_team = bot_team
        self.kill_reward = kill_reward
        self.headshot_bonus = headshot_bonus
        # Bounded, outcome-free shaping: pays only for pulling the trigger (0 when idle) and is
        # capped far below a single kill so a failed episode can never out-earn a win.
        self.shot_shaping = shot_shaping
        self.shot_shaping_cap = shot_shaping_cap
        self.success_bonus = success_bonus

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "map": "aim_botz",
            "num_bots": self.num_bots,
            "bot_team": self.bot_team,
            "bots_stationary": True,
            "bot_difficulty": 0,
            "respawn_bots": True,
            "weapon": self.weapon,
            "player_pos": [0.0, 0.0, 64.03125],
            "player_angles": [0.0, 0.0],
            "episode_seconds": self.episode_seconds,
            "cvars": {
                "weapon_accuracy_nospread": 1,
                "sv_infinite_ammo": 2,
                "mp_damage_scale_t_body": 5,
                "mp_damage_scale_t_head": 5,
                "mp_damage_scale_ct_body": 5,
                "mp_damage_scale_ct_head": 5,
                "mp_free_armor": 0,
                "mp_ct_default_secondary": "",
            },
            "commands": ["bot_dont_shoot 1"],
        }

    def start_matches(self, state: Any) -> bool | str:
        if not float(state["map_loaded"]):
            return "map not loaded"
        if not float(state["playing"]) or not float(state["alive"]):
            return "player is not alive and playing"
        if not float(state["has_weapon"]):
            return "player has no active weapon"
        if int(state["bots"]) < self.num_bots:
            return f"expected {self.num_bots} bots, engine reports {int(state['bots'])}"
        return True

    def begin(self, initial: ResetResult) -> None:
        s = initial.observation["state"]
        self.kills0 = int(s["kills"])
        self.last_kills = self.kills0
        self.step_no = 0
        self.shaping_paid = 0.0

    def describe(self, state: Any) -> str:
        return (
            f"Aim trainer. Aim yaw={float(state['yaw']):.1f} pitch={float(state['pitch']):.1f}. "
            f"Kills={int(state['kills']) - self.kills0} of {self.target_kills}, deaths={int(state['deaths'])}, "
            f"health={float(state['health']):.0f}, ammo={int(state['ammo_clip'])}/{int(state['ammo_reserve'])}, "
            f"time={self.step_no / STEP_HZ:.1f}s of {self.episode_seconds}s."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        self.step_no += 1
        state = transition.observation["state"]
        kinds = [e.kind for e in transition.events]
        new_kills = kinds.count("kill")
        headshots = kinds.count("headshot")
        shots = kinds.count("shot")
        kills = int(state["kills"]) - self.kills0
        self.last_kills = int(state["kills"])
        shaping = 0.0
        if shots:
            shaping = min(shots * self.shot_shaping, max(0.0, self.shot_shaping_cap - self.shaping_paid))
            self.shaping_paid += shaping
        success = kills >= self.target_kills
        died = "death" in kinds or not float(state["alive"])
        return TaskResult(
            reward_terms={
                "kill": self.kill_reward * new_kills,
                "headshot": self.headshot_bonus * min(headshots, new_kills),
                "shots": shaping,
                "success": self.success_bonus if success else 0.0,
            },
            terminated=success,
            reason="success" if success else None,
            metrics={"kills": kills, "deaths": int(state["deaths"]), "died": int(died)},
            progress=min(kills / self.target_kills, 1.0),
            success=success,
        )


TASKS = {"aimbotz": Aimbotz}
