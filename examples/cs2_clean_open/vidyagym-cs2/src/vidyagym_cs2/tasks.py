"""Tasks: start conditions, reward, and termination for CS2 aim training on aim_botz.

All task data (layout, spawn, respawn pool, rules) lives here and reaches the bridge through
`reset_options`. The bridge only builds what it is sent and reports facts (state + events).
"""

import math
import random
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

# Player stands on the open flat floor of aim_botz looking down +x (yaw 0).
PLAYER_SPAWN = (-177.0, -7.0, 64.03125)
PLAYER_ANGLES = (0.0, 0.0)  # pitch, yaw
FLOOR_Z = 64.03125
EYE_HEIGHT = 64.0
CHEST_OFFSET = 40.0


def make_layout(seed: int, n_bots: int, pool_size: int, fov_half_deg: float, dist_range):
    """Deterministic per seed: a pool of open-floor bot positions in front of the player, all
    inside the player's start field of view; the first `n_bots` are the initial bots."""
    rng = random.Random(seed)
    pts: list[list[float]] = []
    tries = 0
    while len(pts) < pool_size and tries < 5000:
        tries += 1
        ang = math.radians(rng.uniform(-fov_half_deg, fov_half_deg))
        dist = rng.uniform(*dist_range)
        p = [round(PLAYER_SPAWN[0] + dist * math.cos(ang), 1),
             round(PLAYER_SPAWN[1] + dist * math.sin(ang), 1), FLOOR_Z]
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 55.0 for q in pts):
            pts.append(p)
    rng.shuffle(pts)
    return pts[:n_bots], pts


def aim_error_deg(player: dict, pos, pitch: float, yaw: float) -> float:
    dx, dy = pos[0] - player["x"], pos[1] - player["y"]
    dz = pos[2] + CHEST_OFFSET - (player["z"] + EYE_HEIGHT)
    ty = math.degrees(math.atan2(dy, dx))
    tp = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return abs((ty - yaw + 180) % 360 - 180) + abs(tp - pitch)


class Aim:
    id = "aim"
    max_steps = 120  # 30 s of game time at step_hz=4
    STEP_HZ = 4

    KILL_REWARD = 1.0
    SHAPING_PER_DEG = 0.004
    SHAPING_CAP = 0.5  # strictly below one kill, so a failed episode never out-earns a win
    SUCCESS_KILLS = 3

    def __init__(self, n_bots: int = 4, pool_size: int = 24, fov_half_deg: float = 36.0,
                 dist_min: float = 190.0, dist_max: float = 320.0, respawn_delay_s: float = 0.7,
                 weapon: str = "ak47"):
        self.n_bots, self.pool_size, self.fov_half_deg = n_bots, pool_size, fov_half_deg
        self.dist_range = (dist_min, dist_max)
        self.respawn_delay_s, self.weapon = respawn_delay_s, weapon
        self.steps = 0
        self.shaping_paid = 0.0
        self.kills = 0
        self._prev_state: dict | None = None
        self._prev_priv: dict | None = None

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        bots, pool = make_layout(seed or 0, self.n_bots, self.pool_size, self.fov_half_deg, self.dist_range)
        self.expected_bots = len(bots)
        return {
            "map": "aim_botz",
            "player_spawn": list(PLAYER_SPAWN),
            "player_angles": list(PLAYER_ANGLES),
            "bots": bots,
            "respawn_points": pool,
            "respawn_delay_s": self.respawn_delay_s,
            "weapon": self.weapon,
        }

    def start_matches(self, state: Any) -> bool:
        """Real engine-observed readiness: player alive at the spawn, all bots present and alive."""
        return (
            float(state["health"]) > 0
            and abs(float(state["x"]) - PLAYER_SPAWN[0]) < 8.0
            and abs(float(state["y"]) - PLAYER_SPAWN[1]) < 8.0
            and abs(float(state["z"]) - PLAYER_SPAWN[2]) < 8.0
            and int(state["n_bots"]) == getattr(self, "expected_bots", self.n_bots)
            and int(state["bots_alive"]) == int(state["n_bots"])
            and int(state["kills"]) == 0
        )

    def begin(self, initial: ResetResult) -> None:
        self.steps, self.shaping_paid, self.kills = 0, 0.0, 0
        self._prev_state = dict(initial.observation["state"])
        self._prev_priv = (initial.info or {}).get("privileged") or (initial.info or {}).get("reset", {}).get("privileged")

    def describe(self, state: Any) -> str:
        return (
            f"t={self.steps / self.STEP_HZ:.1f}s/{self.max_steps / self.STEP_HZ:.0f}s. You are at "
            f"({float(state['x']):.0f},{float(state['y']):.0f},{float(state['z']):.0f}) aiming yaw "
            f"{float(state['yaw']):.1f} pitch {float(state['pitch']):.1f}, health {float(state['health']):.0f}. "
            f"Kills {int(state['kills'])}, deaths {int(state['deaths'])}, "
            f"{int(state['bots_alive'])}/{int(state['n_bots'])} bots standing in front of you."
        )

    def _nearest(self, priv, state, pitch, yaw):
        best = None
        for b in (priv or {}).get("bots", []):
            if not b.get("alive"):
                continue
            e = aim_error_deg(state, b["pos"], pitch, yaw)
            if best is None or e < best[0]:
                best = (e, b["userid"], b["pos"])
        return best

    def evaluate(self, transition: Transition) -> TaskResult:
        self.steps += 1
        state = transition.observation["state"]
        priv = (transition.info or {}).get("privileged")
        n_kills = sum(1 for e in transition.events if e.kind == "kill")
        self.kills += n_kills
        # Delta-progress shaping: how much the *aim motion* this step closed the angle to the
        # target that was nearest before the step (bots held fixed -> 0.0 when standing still).
        shaping = 0.0
        prev = self._prev_state
        if prev is not None and self._prev_priv and n_kills == 0:
            tgt = self._nearest(self._prev_priv, prev, float(prev["pitch"]), float(prev["yaw"]))
            if tgt is not None:
                e0 = tgt[0]
                e1 = aim_error_deg(prev, tgt[2], float(state["pitch"]), float(state["yaw"]))
                shaping = max(0.0, e0 - e1) * self.SHAPING_PER_DEG
                shaping = min(shaping, self.SHAPING_CAP - self.shaping_paid)
                self.shaping_paid += shaping
        self._prev_state, self._prev_priv = dict(state), priv or self._prev_priv
        success = self.kills >= self.SUCCESS_KILLS
        return TaskResult(
            reward_terms={"kill": self.KILL_REWARD * n_kills, "aim_progress": shaping},
            terminated=False,
            reason="success" if success else None,
            metrics={"kills": self.kills, "shaping_paid": self.shaping_paid},
            progress=min(self.kills / self.SUCCESS_KILLS, 1.0) * 0.99,
            success=success,
        )


TASKS = {"aim": Aim}
