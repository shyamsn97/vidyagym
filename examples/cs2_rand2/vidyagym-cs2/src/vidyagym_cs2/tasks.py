"""Tasks: start conditions, reward, and termination. They never touch the game directly.

All task data (map, player start, bot layout region, time limit, cvars) lives here and reaches the
bridge through `reset_options`. The bridge samples bot positions inside the region we describe, so
every episode and every respawn lands on fresh randomized spots.
"""

import math
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

PLAYER_START = {"pos": [450.0, 0.0, 0.03], "yaw": 0.0, "pitch": 0.0}
CVARS = {
    "sv_cheats": 1,
    "bot_stop": 1,
    "bot_dont_shoot": 1,
    "sv_infinite_ammo": 1,
    "mp_respawn_on_death_t": 1,
    "mp_respawnwavetime_t": 0,
    "mp_respawn_immunitytime": -1,
}


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Aimbotz:
    id = "aimbotz"
    max_steps = 130  # 30 game-seconds at the calibrated 4 Hz plus slack; the time limit ends the episode first
    SHAPING_CAP = 0.3  # strictly below one kill (1.0)

    def __init__(self, episode_s: float = 30.0, bots: int = 6, dist_min: float = 250.0,
                 dist_max: float = 550.0, spread_deg: float = 30.0):
        self.episode_s, self.bots = episode_s, bots
        self.dist_min, self.dist_max, self.spread_deg = dist_min, dist_max, spread_deg

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "map": "aim_botz",
            "cvars": dict(CVARS),
            "player": dict(PLAYER_START),
            "bots": {
                "count": self.bots,
                "slots": list(range(2, 12)),
                "park": [-900.0, 0.0, 0.03],
                "region": {"origin": PLAYER_START["pos"][:2], "yaw": PLAYER_START["yaw"], "spread_deg": self.spread_deg,
                           "dist_min": self.dist_min, "dist_max": self.dist_max, "z": 0.03, "min_sep": 80.0},
            },
            "respawn": {"enabled": True, "delay_s": 0.4},
            "episode_s": self.episode_s,
            "settle_s": 0.8,
        }

    def start_matches(self, state: Any) -> bool:
        """Engine-observed readiness: map loaded (pose live), player alive, all bots placed, full clock."""
        return (
            float(state.get("player_alive", 0)) > 0.5
            and int(state.get("bots_alive", 0)) >= self.bots
            and float(state.get("time_left_s", 0)) >= self.episode_s - 5.0
            and float(state.get("z", 0)) > 1.0  # eye height: a real pawn exists (0 on the loading screen)
        )

    def begin(self, initial: ResetResult) -> None:
        s = initial.observation["state"]
        self.prev_err = abs(wrap(float(s["yaw"]) - PLAYER_START["yaw"]))
        self.shaped = 0.0
        self.kills_seen = int(s["kills"])

    def describe(self, state: Any) -> str:
        return (f"Aim trainer. Kills {int(state['kills'])}, time left {float(state['time_left_s']):.1f}s, "
                f"elapsed {float(state['elapsed_s']):.1f}s, bots up {int(state['bots_alive'])}. "
                f"View yaw {float(state['yaw']):.1f} pitch {float(state['pitch']):.1f} deg.")

    def evaluate(self, transition: Transition) -> TaskResult:
        s = transition.observation["state"]
        kills = int(s["kills"])
        new = max(0, kills - self.kills_seen)
        self.kills_seen = max(self.kills_seen, kills)
        # bounded delta-progress shaping: turning the view toward the target sector (0 when idle)
        err = abs(wrap(float(s["yaw"]) - PLAYER_START["yaw"]))
        gain = max(0.0, self.prev_err - err)
        self.prev_err = err
        shaping = min(0.004 * min(gain, 15.0), max(0.0, self.SHAPING_CAP - self.shaped))
        self.shaped += shaping
        done = float(s["time_left_s"]) <= 0.0
        return TaskResult(
            reward_terms={"kill": 1.0 * new, "aim_progress": shaping},
            terminated=done,
            reason="time_up" if done else None,
            metrics={"kills": float(kills), "elapsed_s": float(s["elapsed_s"])},
            progress=min(kills / 20.0, 0.99),
            success=False,
        )


TASKS = {"aimbotz": Aimbotz}
