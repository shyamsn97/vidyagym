"""Privileged scripted teacher: reads exact bot positions from info["privileged"] and aims/fires
through the real standard action space (yaw/pitch mouse deltas + mouse_left)."""

import math

from vidyagym.gym.input_space import STANDARD_NOOP_ACTION

from .tasks import CHEST_OFFSET, EYE_HEIGHT

YAW_LIM, PITCH_LIM = 30.0, 15.0
FIRE_TOL_DEG = 3.0
DEADBAND_DEG = 1.6  # the discretized mouse bins nearest zero are ~2.5 deg: hold still inside this
GAIN = 0.7
YAW_SIGN = -1.0   # +yaw action (mouse right) -> game yaw decreases; calibrated live
PITCH_SIGN = 1.0  # +pitch action -> +game pitch (look down)


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class Teacher:
    def __init__(self, env=None):
        self.priv = None
        self.fire_hold = 0

    def reset(self, info=None):
        self.priv = None
        self.fire_hold = 0

    def act(self, obs, info):
        priv = (info or {}).get("privileged") or ((info or {}).get("reset") or {}).get("privileged")
        if priv:
            self.priv = priv
        s = obs["state"]
        noop = dict(STANDARD_NOOP_ACTION)
        if not self.priv:
            return noop
        px, py, pz = float(s["x"]), float(s["y"]), float(s["z"])
        yaw, pitch = float(s["yaw"]), float(s["pitch"])
        best = None
        for b in self.priv.get("bots", []):
            if not b.get("alive"):
                continue
            x, y, z = b["pos"]
            dx, dy, dz = x - px, y - py, z + CHEST_OFFSET - (pz + EYE_HEIGHT)
            ty = math.degrees(math.atan2(dy, dx))
            tp = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
            dyaw, dpitch = _wrap(ty - yaw), tp - pitch
            err = abs(dyaw) + abs(dpitch)
            if best is None or err < best[0]:
                best = (err, dyaw, dpitch)
        if best is None:
            return noop
        err, dyaw, dpitch = best
        on = math.hypot(dyaw, dpitch) < FIRE_TOL_DEG
        if abs(dyaw) < DEADBAND_DEG: dyaw = 0.0
        if abs(dpitch) < DEADBAND_DEG: dpitch = 0.0
        return {
            **STANDARD_NOOP_ACTION,
            "yaw": max(-YAW_LIM, min(YAW_LIM, GAIN * YAW_SIGN * dyaw)),
            "pitch": max(-PITCH_LIM, min(PITCH_LIM, GAIN * PITCH_SIGN * dpitch)),
            "mouse_left": 1 if on else 0,
        }
