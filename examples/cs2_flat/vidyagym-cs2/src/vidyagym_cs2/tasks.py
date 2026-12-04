"""Aim task: every task constant lives here and reaches the bridge via `reset_options`."""

import math
import random
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

PLAYER_EYE = 64.0
HEAD_Z = 62.0  # aim height above a bot's feet


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def angle_to(state: dict, pos: list[float]) -> tuple[float, float]:
    """(yaw_err, pitch_err) in degrees from the current view to a bot at `pos` (Source convention)."""
    dx, dy = pos[0] - float(state["x"]), pos[1] - float(state["y"])
    dz = (pos[2] + HEAD_Z) - (float(state["z"]) + PLAYER_EYE)
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return wrap(yaw - float(state["yaw"])), pitch - float(state["pitch"])


class Aim:
    id = "aim"
    max_steps = 450  # 45 s at 10 Hz

    KILL_GOAL = 14
    KILL_REWARD = 1.0
    SUCCESS_BONUS = 5.0
    SHAPING_SCALE = 0.01  # per degree of new best angular error
    SHAPING_CAP = 0.5  # < one kill, so shaping can never out-earn a win

    def __init__(self, bot_count: int = 5, episode_seconds: float = 45.0):
        self.bot_count = bot_count
        self.episode_seconds = episode_seconds

    PLAYER_POS = (900.0, -800.0)  # open flat floor beside the arena's central enclosure
    PLAYER_YAW = 90.0  # facing +y along the free strip

    def _pool(self) -> list[list[float]]:
        # Varied bearings (+-24 deg) and ranges (3.5-7.5 m) in front of the player on the open floor.
        pool = []
        for dist in (350.0, 450.0, 550.0, 650.0, 750.0):
            for bearing in (-24, -16, -8, 0, 8, 16, 24):
                a = math.radians(self.PLAYER_YAW + bearing)
                pool.append([round(self.PLAYER_POS[0] + dist * math.cos(a), 1),
                             round(self.PLAYER_POS[1] + dist * math.sin(a), 1), 0.0])
        return pool

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        rng = random.Random(seed or 0)
        pool = self._pool()
        spots = rng.sample(pool, self.bot_count)
        return {
            "map": "aim_botz",
            "player": {"pos": [*self.PLAYER_POS, 40.0], "yaw": self.PLAYER_YAW, "pitch": 0.0},
            "bots": {"count": self.bot_count, "spots": spots, "pool": pool,
                     "relocate_on_kill": True, "respawn_delay_s": 1.0},
            "weapon": "weapon_ak47",
            "infinite_ammo": "reserve",
            "invulnerable": True,
        }

    def start_matches(self, state: Any) -> bool | str:
        if float(state.get("map_loaded", 0)) < 1:
            return "aim_botz is not loaded"
        if float(state.get("health", 0)) <= 0:
            return "player is not alive"
        if float(state.get("bots", 0)) < self.bot_count:
            return f"only {state.get('bots')} of {self.bot_count} bots present"
        if abs(float(state["x"]) - self.PLAYER_POS[0]) > 60 or abs(float(state["y"]) - self.PLAYER_POS[1]) > 60:
            return "player is not at the start spot"
        if abs(wrap(float(state["yaw"]) - self.PLAYER_YAW)) > 10:
            return "player is not facing the bots"
        if float(state.get("kills", 0)) != 0:
            return "kill counter was not zeroed"
        return True

    def begin(self, initial: ResetResult) -> None:
        self.kills = 0
        self.shaping = 0.0
        self.best_err = None
        self.last_state = initial.observation["state"]

    def describe(self, state: Any) -> str:
        left = max(0.0, self.episode_seconds - float(state["elapsed"]))
        return (f"Aim trainer. Position x={float(state['x']):.0f} y={float(state['y']):.0f}, "
                f"yaw={float(state['yaw']):.1f} pitch={float(state['pitch']):.1f}, "
                f"health {float(state['health']):.0f}, ammo {float(state['ammo']):.0f}, "
                f"kills {float(state['kills']):.0f}, {left:.1f}s left.")

    def _nearest_error(self, state: Any, info: dict) -> float | None:
        bots = (info.get("privileged") or {}).get("bots") or []
        errs = []
        for b in bots:
            if b.get("alive_est", True):
                ye, pe = angle_to(state, b["pos"])
                errs.append(math.hypot(ye, pe))
        return min(errs) if errs else None

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kills = sum(1 for e in transition.events if e.kind == "kill")
        self.kills += kills
        err = self._nearest_error(state, transition.info)
        shaping = 0.0
        if kills:
            self.best_err = None  # new target set: restart the new-best tracker
        elif err is not None:
            if self.best_err is None:
                self.best_err = err
            elif err < self.best_err:
                shaping = min((self.best_err - err) * self.SHAPING_SCALE, self.SHAPING_CAP - self.shaping)
                self.best_err = err
        shaping = max(0.0, shaping)
        self.shaping += shaping
        success = self.kills >= self.KILL_GOAL
        timeup = float(state["elapsed"]) >= self.episode_seconds
        dead = float(state["health"]) <= 0
        return TaskResult(
            reward_terms={"kills": self.KILL_REWARD * kills, "aim_progress": shaping,
                          "success": self.SUCCESS_BONUS if success else 0.0},
            terminated=success or timeup or dead,
            reason="success" if success else ("time_up" if timeup else ("died" if dead else None)),
            metrics={"kills": float(self.kills), "elapsed": float(state["elapsed"])},
            progress=1.0 if success else min(self.kills / self.KILL_GOAL, 0.99),
            success=success,
        )


TASKS = {"aim": Aim}
