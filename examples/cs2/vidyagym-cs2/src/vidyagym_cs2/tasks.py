"""Tasks: start conditions, reward, and termination. They never touch the game directly.

Aim trainer: the player stands on flat open ground in `aim_botz` facing a row of stationary bots
that respawn in place when killed. Everything about the layout lives here and reaches the
reusable game-wide bridge through `reset_options`.
"""

import math
import random
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

EYE_HEIGHT = 64.0  # source units, standing eye height above the origin


class Aim:
    id = "aim"
    max_steps = 120  # 30 s of game time at the calibrated 4 Hz decision clock

    def __init__(
        self,
        n_bots: int = 6,
        player_pos: tuple[float, float, float] = (0.0, 0.0, 64.0),
        player_yaw: float = 0.0,
        min_dist: float = 800.0,
        max_dist: float = 1400.0,
        arc_deg: float = 45.0,
        min_arc_deg: float = 12.0,
        goal_kills: int = 20,
        weapon: str = "weapon_deagle",
    ):
        self.n_bots = n_bots
        self.player_pos = player_pos
        self.player_yaw = player_yaw
        self.min_dist, self.max_dist, self.arc_deg, self.min_arc_deg = min_dist, max_dist, arc_deg, min_arc_deg
        self.goal_kills = goal_kills
        self.weapon = weapon
        self.slots: list[list[float]] = []

    # -- layout ---------------------------------------------------------------------------
    def make_slots(self, seed: int) -> list[list[float]]:
        """Bots spread over two wings of an arc in front of the start view (none dead ahead, so
        firing straight ahead farms nothing); deterministic per seed."""
        rng = random.Random(seed)
        px, py, pz = self.player_pos
        slots = []
        for i in range(self.n_bots):
            side = 1 if i % 2 == 0 else -1
            band = i // 2 + 1  # 1..ceil(n/2)
            frac = band / ((self.n_bots + 1) // 2)
            off = side * (self.min_arc_deg + frac * (self.arc_deg - self.min_arc_deg)) + rng.uniform(-3, 3)
            ang = math.radians(self.player_yaw + off)
            dist = rng.uniform(self.min_dist, self.max_dist)
            slots.append([round(px + dist * math.cos(ang), 2), round(py + dist * math.sin(ang), 2), pz - EYE_HEIGHT + 0.5])
        return slots

    def start_view(self, seed: int) -> tuple[float, float]:
        """Start yaw/pitch: roughly facing the bots, but with the crosshair off head height."""
        rng = random.Random(seed * 7919 + 1)
        pitch = rng.choice([-1, 1]) * rng.uniform(6.0, 12.0)
        return self.player_yaw + rng.uniform(-5.0, 5.0), pitch

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        self.slots = self.make_slots(seed or 0)
        yaw, pitch = self.start_view(seed or 0)
        return {
            "map": "aim_botz",
            "cvars": {
                "sv_cheats": 1,
                "mp_warmup_end": "",
                "mp_ignore_round_win_conditions": 1,
                "mp_respawn_on_death_t": 1,
                "mp_respawn_on_death_ct": 1,
                "mp_respawnwavetime_t": 0,
                "mp_respawnwavetime_ct": 0,
                "mp_respawn_immunitytime": 0,
                "mp_roundtime": 60,
                "mp_freezetime": 0,
                "mp_buy_anywhere": 0,
                "mp_limitteams": 0,
                "mp_autoteambalance": 0,
                "mp_humanteam": "any",
                "sv_infinite_ammo": 2,
                "bot_stop": 1,
                "mp_teammates_are_enemies": 1,
                "mp_friendlyfire": 1,
                "bot_dont_shoot": 1,
                "bot_ignore_enemies": 1,
                "bot_difficulty": 0,
                "mp_t_default_primary": "",
                "mp_ct_default_primary": "",
                "cl_showpos": 0,
            },
            # the map's menu boards are func_buttons that bullets press (settings, "disconnect"...)
            "console": ["ent_fire func_button Lock"],
            "player": {
                "pos": list(self.player_pos),
                "yaw": yaw,
                "pitch": pitch,
                "weapon": self.weapon,
                "team": "ct",
            },
            "bots": {"team": "ct", "positions": self.slots, "hold_hz": 10.0},
        }

    # -- Task API -------------------------------------------------------------------------
    def start_matches(self, state: Any) -> bool | str:
        if not float(state["live"]):
            return "no live game-state feed (game not in a map)"
        if not float(state["alive"]):
            return "player is not alive"
        if int(state["bots"]) < self.n_bots:
            return f"only {int(state['bots'])}/{self.n_bots} bots present"
        if float(state["ammo_clip"]) <= 0:
            return "player has no weapon ammo"
        dx = float(state["x"]) - self.player_pos[0]
        dy = float(state["y"]) - self.player_pos[1]
        if math.hypot(dx, dy) > 24.0:
            return f"player not at the start position (off by {math.hypot(dx, dy):.0f} units)"
        return True

    def begin(self, initial: ResetResult) -> None:
        s = initial.observation["state"]
        self.steps = 0
        self.kills = 0
        self.aim_paid = 0.0
        self.prev_clip = float(s["ammo_clip"])
        self.best_err = self._aim_error(s)

    def _aim_error(self, s: Any) -> float:
        """Smallest angle (deg) between the crosshair and a target slot (head height)."""
        ex, ey, ez = float(s["x"]), float(s["y"]), float(s["z"])
        fx, fy, fz = float(s["fwd_x"]), float(s["fwd_y"]), float(s["fwd_z"])
        best = 180.0
        for sx, sy, sz in self.slots:
            vx, vy, vz = sx - ex, sy - ey, sz + 60.0 - ez
            n = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            c = max(-1.0, min(1.0, (vx * fx + vy * fy + vz * fz) / n))
            best = min(best, math.degrees(math.acos(c)))
        return best

    def describe(self, state: Any) -> str:
        return (
            f"Aim trainer. Time {float(state['elapsed_s']):.1f}s. Kills {int(state['kills'])}/{self.goal_kills}. "
            f"Ammo {int(state['ammo_clip'])}. "
            f"Health {float(state['health']):.0f}. View yaw {float(state['yaw']):.1f} pitch {float(state['pitch']):.1f}. "
            f"Crosshair is {self._aim_error(state):.1f} degrees from the nearest bot."
        )

    # Shaping is strictly bounded and delta-based: standing still (noop) earns 0.0, while
    # moving the crosshair closer to a bot earns up to AIM_CAP (well below 1 kill).
    AIM_PER_DEG = 0.01
    AIM_CAP = 0.2

    def action_mask(self, observation: Any) -> None:
        return None

    def evaluate(self, transition: Transition) -> TaskResult:
        s = transition.observation["state"]
        self.steps += 1
        kills = sum(1 for e in transition.events if e.kind == "kill")
        self.kills += kills
        err = self._aim_error(s)
        delta = max(0.0, self.best_err - err)
        if err < self.best_err:
            self.best_err = err
        aim = min(self.AIM_PER_DEG * delta, self.AIM_CAP - self.aim_paid)
        self.aim_paid += aim
        success = self.kills >= self.goal_kills
        return TaskResult(
            reward_terms={
                "kill": 1.0 * kills,
                "aim": aim,
                "success": 2.0 if success else 0.0,
            },
            terminated=success,
            reason="success" if success else None,
            metrics={"kills": float(self.kills), "aim_error_deg": err},
            progress=1.0 if success else min(0.99, self.kills / self.goal_kills),
            success=success,
        )


TASKS = {"aim": Aim}
