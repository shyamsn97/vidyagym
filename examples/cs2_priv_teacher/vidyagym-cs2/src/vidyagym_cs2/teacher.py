"""Privileged scripted teacher: reads exact bot angles from `info["privileged"]` and acts only
through the real keyboard/mouse action space (yaw/pitch deltas + mouse_left).

Calibrated live: a commanded yaw of +x degrees turns the view by -x game degrees (right), a
commanded pitch of +x looks down x degrees, and the angle observation lags the mouse by one
step, so the teacher subtracts the turn it already commanded before choosing the next one.
"""

import numpy as np

from vidyagym.gym.actions import ActionConfig
from vidyagym.gym.input_space import STANDARD_ACTION_SPACE, STANDARD_KEYS

_CFG = ActionConfig()
YAW_BINS = _CFG.table("yaw", STANDARD_ACTION_SPACE["yaw"])
PITCH_BINS = _CFG.table("pitch", STANDARD_ACTION_SPACE["pitch"])
FIRE_TOL_DEG = 1.5


def _nearest(table, want):
    return float(table[int(np.argmin(np.abs(table - want)))])


class Teacher:
    def __init__(self, env=None):
        self.reset()

    def reset(self, info=None):
        self.pend_yaw = 0.0  # game-degree effect of the last command, not yet visible in the observation
        self.pend_pitch = 0.0
        self.target = None

    def act(self, obs, info):
        act = {k: 0 for k in STANDARD_KEYS}
        act["yaw"], act["pitch"] = 0.0, 0.0
        priv = (info or {}).get("privileged") or {}
        bots = [b for b in priv.get("bots", []) if b["alive"]]
        state = obs.get("state", {}) if isinstance(obs, dict) else {}
        if float(state.get("ammo_clip", 30)) < 2:
            act["r"] = 1
        if not bots:
            self.pend_yaw = self.pend_pitch = 0.0
            return act
        def remaining(b):
            return b["d_yaw"] - self.pend_yaw, b["d_pitch"] - self.pend_pitch
        cur = next((b for b in bots if b["id"] == self.target), None)
        if cur is None:
            cur = min(bots, key=lambda b: abs(remaining(b)[0]) + abs(remaining(b)[1]))
            self.target = cur["id"]
        ry, rp = remaining(cur)
        yq, pq = _nearest(YAW_BINS, -ry), _nearest(PITCH_BINS, rp)
        if abs(ry) < FIRE_TOL_DEG and abs(rp) < FIRE_TOL_DEG:
            yq, pq = 0.0, 0.0
            act["mouse_left"] = 1 if not act["r"] else 0
        act["yaw"], act["pitch"] = yq, pq
        self.pend_yaw, self.pend_pitch = -yq, pq
        return act


def make_teacher(env=None):
    return Teacher(env)
