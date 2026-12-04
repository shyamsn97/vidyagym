"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Source of truth for every task constant (arena layout, bot count, rules); the bridge only builds
what `reset_options` sends.
"""

import math
import random
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

MAP = "aim_botz"
PLAYER_POS = (0.0, 0.0, 0.0)  # standing on the flat arena floor; eye height is 64 units
PLAYER_ANGLES = (0.0, 0.0)  # pitch, yaw: looking straight down the open ground (+x)


def make_bot_positions(seed: int, count: int) -> list[list[float]]:
    """Stationary bots on a gently jittered arc directly in front of the starting view."""

    rng = random.Random(seed)
    out = []
    for i in range(count):
        frac = (i + 0.5) / count - 0.5  # -0.5 .. 0.5
        yaw = math.radians(frac * 70.0 + rng.uniform(-3, 3))  # inside the ~90 degree view
        dist = rng.uniform(260.0, 420.0)
        out.append([round(dist * math.cos(yaw), 1), round(dist * math.sin(yaw), 1), 0.0])
    return out


def _angular_error(bots: list[dict]) -> float | None:
    alive = [b for b in bots if b["alive"]]
    if not alive:
        return None
    return min(math.hypot(b["d_yaw"], b["d_pitch"]) for b in alive)


class Aimbotz:
    id = "aimbotz"
    max_steps = 240  # 60 s at 4 Hz
    kill_reward = 1.0
    success_kills = 15
    success_bonus = 5.0
    shaping_scale = 0.01  # reward per degree of NEW best aim error on the current target set
    shaping_cap = 2.0  # total shaping per episode; far below a winning episode (>= 20)

    def __init__(self, bots: int = 8, respawn_delay_s: float = 1.0):
        self.bots = bots
        self.respawn_delay_s = respawn_delay_s

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "map": MAP,
            "cvars": {
                "mp_ignore_round_win_conditions": 1,
                "mp_respawn_on_death_t": 1,
                "mp_respawn_on_death_ct": 1,
                "mp_respawnwavetime_t": 0,
                "mp_freezetime": 0,
                "mp_roundtime": 60,
                "mp_maxmoney": 0,
                "mp_autokick": 0,
                "sensitivity": 1,
                "m_yaw": 0.022,
                "m_pitch": 0.022,
            },
            "player": {"pos": list(PLAYER_POS), "angles": list(PLAYER_ANGLES)},
            "loadout": {"weapon": "weapon_ak47", "infinite_ammo": 2},
            "bots": {
                "count": self.bots,
                "team": "T",
                "positions": make_bot_positions(seed or 0, self.bots),
                "respawn_delay_s": self.respawn_delay_s,
            },
        }

    def start_matches(self, state: Any) -> bool:
        return (
            float(state["map_loaded"]) == 1.0
            and float(state["alive"]) == 1.0
            and float(state["bots_present"]) >= self.bots
            and float(state["bots_alive"]) >= 1.0
            and float(state["health"]) > 0.0
        )

    def begin(self, initial: ResetResult) -> None:
        self.kills = 0.0
        self.shaping_paid = 0.0
        self.best_err = None
        self._bots = (initial.info.get("privileged") or {}).get("bots", [])
        self.best_err = _angular_error(self._bots)

    def describe(self, state: Any) -> str:
        return (
            f"Aim trainer on aim_botz. Position x={float(state['x']):.0f} y={float(state['y']):.0f}, "
            f"aim yaw={float(state['yaw']):.1f} pitch={float(state['pitch']):.1f}. "
            f"Health {float(state['health']):.0f}, ammo {float(state['ammo_clip']):.0f}. "
            f"Kills {float(state['kills']):.0f} with {float(state['bots_alive']):.0f} of "
            f"{float(state['bots_present']):.0f} bots standing. Time {float(state['time_s']):.1f}s."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kills_now = float(state["kills"])
        new_kills = max(0.0, kills_now - self.kills)
        self.kills = max(self.kills, kills_now)
        priv = (getattr(transition, "info", None) or {}).get("privileged") or {}
        err = _angular_error(priv.get("bots", [])) if priv else None
        shaping = 0.0
        if new_kills > 0:
            self.best_err = None  # new target: its progress counts afresh
        elif err is not None:
            if self.best_err is None:
                self.best_err = err
            elif err < self.best_err:
                shaping = min(self.shaping_scale * (self.best_err - err), self.shaping_cap - self.shaping_paid)
                self.best_err = err
        shaping = max(0.0, shaping)
        self.shaping_paid += shaping
        success = self.kills >= self.success_kills
        return TaskResult(
            reward_terms={
                "kill": self.kill_reward * new_kills,
                "aim_progress": shaping,
                "success": self.success_bonus if success and new_kills > 0 else 0.0,
            },
            terminated=success,
            reason="success" if success else None,
            metrics={"kills": self.kills, "aim_error_deg": err if err is not None else -1.0},
            progress=min(self.kills / self.success_kills, 1.0),
            success=success,
        )


TASKS = {"aimbotz": Aimbotz}
