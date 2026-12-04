"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Every constant of the aim-training scene (arena region, bot count, cvars, spawn) lives here and
reaches the reusable bridge through `reset_options`.
"""

import math
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

EYE_HEIGHT = 64.0
AIM_Z_OFFSET = 4.0  # just under the eye point: inside the head hitbox


def angle_to(eye: list[float], target: list[float]) -> tuple[float, float]:
    """(pitch, yaw) in CS2 degrees (pitch > 0 looks down) from `eye` to `target`."""
    dx, dy, dz = target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]
    return -math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx))


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def aim_error(state: dict, priv: dict | None) -> tuple[float, int | None]:
    """Angular distance (deg) from the crosshair to the nearest alive bot, and that bot's id."""
    if not priv or not priv.get("bots") or not priv.get("eye"):
        return float("nan"), None
    best, best_id = float("inf"), None
    for bot in priv["bots"]:
        tgt = list(bot["eye"])
        tgt[2] -= AIM_Z_OFFSET
        pitch, yaw = angle_to(priv["eye"], tgt)
        err = math.hypot(wrap(yaw - float(state["yaw"])), pitch - float(state["pitch"]))
        if err < best:
            best, best_id = err, bot["id"]
    return best, best_id


class Aim:
    id = "aim"
    max_steps = 165  # 30 s at 5 Hz plus slack; the real limit is `duration_s` of game time

    def __init__(
        self,
        duration_s: float = 30.0,
        n_bots: int = 5,
        min_dist: float = 180.0,
        max_dist: float = 520.0,
        half_fov: float = 50.0,
        min_sep: float = 90.0,
        success_kills: int = 8,
    ):
        self.duration_s = duration_s
        self.n_bots = n_bots
        self.region_cfg = dict(min_dist=min_dist, max_dist=max_dist, half_fov=half_fov, min_sep=min_sep)
        self.success_kills = success_kills
        self.spawn = (0.0, 0.0, 0.03)  # floor of the aim_botz arena (aim_botz origin)
        self.yaw = 180.0

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "rules": {
                "cvars": {
                    "bot_stop": 1, "bot_dont_shoot": 1, "bot_quota_mode": "normal",
                    "mp_ignore_round_win_conditions": 1, "mp_respawn_on_death_t": 1,
                    "mp_respawn_on_death_ct": 1, "mp_respawn_immunity_time": 0,
                    "mp_freezetime": 0, "mp_warmuptime": 0, "sv_infinite_ammo": 1,
                    "sensitivity": 1.0, "m_yaw": 0.022, "m_pitch": 0.022,
                }
            },
            "player": {
                "pos": list(self.spawn), "yaw": self.yaw, "pitch": 0.0,
                "loadout": ["weapon_ak47", "weapon_knife"],
            },
            "bots": {
                "count": self.n_bots,
                "region": {
                    "center": list(self.spawn), "yaw": self.yaw, "eye_height": EYE_HEIGHT,
                    "ground_tol": 6.0, **self.region_cfg,
                },
            },
        }

    def start_matches(self, state: Any) -> bool:
        """Engine-observed readiness: alive player at the spawn with a fresh episode clock and bots up."""
        try:
            alive = float(state["health"]) > 0
            at_spawn = math.hypot(float(state["x"]) - self.spawn[0], float(state["y"]) - self.spawn[1]) < 40
            fresh = float(state["time"]) < 3.0 and int(state["kills"]) == 0
            bots_up = int(state["bots"]) == self.n_bots
        except (KeyError, TypeError, ValueError):
            return False
        return alive and at_spawn and fresh and bots_up

    def begin(self, initial: ResetResult) -> None:
        priv = (initial.info or {}).get("privileged")
        self.kills_seen = 0
        self.shaping_total = 0.0
        self.best_err: dict[int, float] = {}
        err, bot = aim_error(initial.observation["state"], priv)
        self.target = bot
        if bot is not None:
            self.best_err[bot] = err

    def describe(self, state: Any) -> str:
        left = max(0.0, self.duration_s - float(state["time"]))
        return (
            f"Aim trainer on aim_botz. Time left {left:.1f}s. Kills {int(state['kills'])}, "
            f"shots {int(state['shots'])}, hits {int(state['hits'])}. "
            f"You are at ({float(state['x']):.0f}, {float(state['y']):.0f}, {float(state['z']):.0f}) "
            f"looking yaw {float(state['yaw']):.1f} pitch {float(state['pitch']):.1f}, "
            f"health {int(state['health'])}, ammo {int(state['ammo'])}."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kills = int(state["kills"])
        new_kills = max(0, kills - self.kills_seen)
        self.kills_seen = max(self.kills_seen, kills)
        kinds = {e.kind for e in transition.events}
        shaping = 0.0
        priv = (transition.info or {}).get("privileged")
        err, bot = aim_error(state, priv)
        if new_kills or "bot_spawn" in kinds or bot is None or bot != self.target:
            # Target changed (kill / respawn): restart the progress baseline instead of paying for it.
            self.target = bot
            self.best_err = {} if bot is None else {bot: err}
        elif err < self.best_err.get(bot, float("inf")) - 0.05:
            gain = self.best_err[bot] - err  # new best angular error on this target: pays once
            self.best_err[bot] = err
            shaping = min(gain / 180.0, 0.5 - self.shaping_total)
            shaping = max(shaping, 0.0)
            self.shaping_total += shaping
        done = float(state["time"]) >= self.duration_s
        success = kills >= self.success_kills
        return TaskResult(
            reward_terms={"kill": float(new_kills), "aim_progress": shaping},
            terminated=done,
            reason="time_up" if done else None,
            metrics={"kills": float(kills), "shots": float(state["shots"]), "hits": float(state["hits"])},
            progress=min(kills / self.success_kills, 1.0) if success else min(kills / self.success_kills, 0.99),
            success=success,
        )


TASKS = {"aim": Aim}
