"""Aim-training task on aim_botz: kill as many stationary, respawning bots as possible.

Every task constant (map, player pose, bot layout, loadout) lives here and reaches the bridge through
`reset_options`; the bridge builds exactly what it is sent.
"""

import math
import random
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

MAP = "aim_botz"
# Player start pose and the open ground the bots stand on (world units, Source 2).
PLAYER = {"x": 591.2, "y": 308.5, "z": 64.03, "yaw": 90.0, "pitch": 0.0}
GROUND_Z = 64.03
EYE_HEIGHT = 64.0
CHEST_HEIGHT = 46.0


def make_layout(seed: int, n_bots: int, min_dist: float, max_dist: float, fov_deg: float) -> list[dict[str, float]]:
    """Deterministic per seed: bots at varied bearings/distances in front of the player's view."""
    rng = random.Random(seed)
    placed: list[tuple[float, float]] = []
    out = []
    tries = 0
    while len(out) < n_bots and tries < 500:
        tries += 1
        ang = math.radians(PLAYER["yaw"] + rng.uniform(-fov_deg / 2, fov_deg / 2))
        dist = rng.uniform(min_dist, max_dist)
        x, y = PLAYER["x"] + dist * math.cos(ang), PLAYER["y"] + dist * math.sin(ang)
        if all(math.hypot(x - px, y - py) > 90.0 for px, py in placed):
            placed.append((x, y))
            out.append({"x": round(x, 1), "y": round(y, 1), "z": GROUND_Z})
    return out


def _aim_error(privileged: dict[str, Any] | None) -> float | None:
    bots = (privileged or {}).get("bots") or []
    if not bots:
        return None
    return min(math.hypot(b["d_yaw"], b["d_pitch"]) for b in bots)


class Aim:
    id = "aim"
    max_steps = 240  # 60 s of play at 4 Hz (fixed episode time limit)
    KILL_REWARD = 1.0
    SHAPING_PER_DEG = 0.004   # reward per degree of new best aim error on the current target
    SHAPING_CAP = 2.0         # strictly below the value of any winning (>=3 kill) episode

    def __init__(self, n_bots: int = 5, min_dist: float = 220.0, max_dist: float = 480.0, fov_deg: float = 60.0,
                 loadout: str = "weapon_ak47"):
        self.n_bots, self.min_dist, self.max_dist, self.fov_deg, self.loadout = n_bots, min_dist, max_dist, fov_deg, loadout
        self.layout: list[dict[str, float]] = []

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        self.layout = make_layout(seed or 0, self.n_bots, self.min_dist, self.max_dist, self.fov_deg)
        return {
            "map": MAP,
            "player": dict(PLAYER),
            "bots": self.layout,
            "loadout": self.loadout,
            "infinite_ammo": True,
            "no_recoil": True,
        }

    def begin(self, initial: ResetResult) -> None:
        self.kills = 0
        self.shaping = 0.0
        self.best_err: float | None = _aim_error(initial.info.get("privileged") if hasattr(initial, "info") else None)

    def start_matches(self, state: Any) -> bool:
        """The start state is only valid with the player alive on the map and every bot slot filled."""
        try:
            return (
                int(state["bots_alive"]) == len(self.layout)
                and len(self.layout) == self.n_bots
                and abs(float(state["z"])) < 10000.0
                and int(state["kills"]) == 0
                and float(state["elapsed_s"]) < 5.0
            )
        except (KeyError, TypeError, ValueError):
            return False

    def describe(self, state: Any) -> str:
        return (
            f"Aim trainer. You are at ({float(state['x']):.0f}, {float(state['y']):.0f}) looking yaw "
            f"{float(state['yaw']):.1f} pitch {float(state['pitch']):.1f}. Kills {int(state['kills'])}, "
            f"bots standing {int(state['bots_alive'])}, {float(state['elapsed_s']):.1f}s elapsed of 60."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        kinds = [e.kind for e in transition.events]
        kills = sum(1 for k in kinds if k == "kill")
        self.kills += kills
        reward = {"kill": self.KILL_REWARD * kills}
        shaping = 0.0
        err = _aim_error((transition.info or {}).get("privileged"))
        if kills:
            self.best_err = None  # new target: ratchet restarts without paying for the jump
        elif err is not None:
            if self.best_err is None:
                self.best_err = err
            elif err < self.best_err:
                shaping = min(self.SHAPING_PER_DEG * (self.best_err - err), max(0.0, self.SHAPING_CAP - self.shaping))
                self.best_err = err
        self.shaping += shaping
        reward["aim_progress"] = shaping
        state = transition.observation["state"]
        return TaskResult(
            reward_terms=reward,
            terminated=False,
            metrics={"kills": float(self.kills), "bots_alive": float(state["bots_alive"])},
            progress=min(0.99, self.kills / 10.0),
            success=False,
        )


TASKS = {"aim": Aim}
