"""Privileged scripted teacher: exact bot bearings from info["privileged"], acting only through the real controls.

The observation lags the camera by one decision, so the teacher subtracts the rotation it commanded on the
previous step (not yet visible in the state) before deciding how far to turn and whether to fire.
"""

import math

from vidyagym import STANDARD_NOOP_ACTION

NOOP = dict(STANDARD_NOOP_ACTION)
# Positive `yaw` action turns right (yaw angle decreases); positive `pitch` action looks down (pitch increases).
YAW_SIGN = -1.0
PITCH_SIGN = 1.0
YAW_LIM, PITCH_LIM = 30.0, 15.0
FIRE_TOL_DEG = 1.6
GAIN = 0.8


class Teacher:
    def __init__(self):
        self.reset()

    def reset(self, info=None):
        self.pend_yaw = 0.0    # rotation (in bearing degrees) commanded last step, not yet in the state
        self.pend_pitch = 0.0

    def act(self, obs, info):
        priv = (info or {}).get("privileged") or {}
        bots = priv.get("bots") or []
        act = dict(NOOP)
        if not bots:
            self.pend_yaw = self.pend_pitch = 0.0
            return act
        # residual error per bot once the pending rotation lands
        def resid(b):
            return b["d_yaw"] - self.pend_yaw, b["d_pitch"] - self.pend_pitch
        tgt = min(bots, key=lambda b: math.hypot(*resid(b)))
        ry, rp = resid(tgt)
        cy = max(-YAW_LIM, min(YAW_LIM, ry * GAIN))
        cp = max(-PITCH_LIM, min(PITCH_LIM, rp * GAIN))
        act["yaw"] = YAW_SIGN * cy
        act["pitch"] = PITCH_SIGN * cp
        # fire when the commanded move leaves us (almost) on target
        act["mouse_left"] = 1 if math.hypot(ry, rp) < FIRE_TOL_DEG + 0.5 * math.hypot(cy, cp) * 0.2 else 0
        self.pend_yaw, self.pend_pitch = cy, cp
        return act


def act(obs, info, env=None):
    t = getattr(act, "_t", None)
    if t is None:
        t = act._t = Teacher()
    return t.act(obs, info)
