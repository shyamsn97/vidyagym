"""Privileged scripted teacher: reads exact bot positions from info["privileged"] (never in the
student's observation) and acts only through the real action space (mouse yaw/pitch + left click)."""

import math

from vidyagym import STANDARD_NOOP_ACTION

AIM_Z = 50.0       # aim at the bot's upper body
FIRE_TOL_DEG = 1.5


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _angles(eye, tgt):
    dx, dy, dz = tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] + AIM_Z - eye[2]
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return yaw, pitch


class Teacher:
    def __init__(self, env=None):
        self.env = env

    def act(self, obs, info, env=None):
        env = env or self.env
        priv = (info or {}).get("privileged") or {}
        targets = priv.get("targets") or {}
        s = obs["state"]
        eye = [float(s["x"]), float(s["y"]), float(s["z"])]
        cy, cp = float(s["yaw"]), float(s["pitch"])
        best = None
        for t in targets.values():
            ty, tp = _angles(eye, t)
            dy, dp = wrap(ty - cy), tp - cp
            err = math.hypot(dy, dp)
            if best is None or err < best[0]:
                best = (err, dy, dp)
        act = dict(STANDARD_NOOP_ACTION)
        if best is None:
            return env.encode(act)
        err, dy, dp = best
        act["yaw"] = -dy      # +yaw = mouse right = view turns right = CS2 yaw decreases
        act["pitch"] = dp     # +pitch = mouse down = view looks down = CS2 pitch increases
        act["mouse_left"] = 1 if err < FIRE_TOL_DEG else 0
        return env.encode(act)


_default = Teacher()


def act(obs, info, env):
    return _default.act(obs, info, env)
