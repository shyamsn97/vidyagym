"""Deterministic scripted teacher.

Finds bots in the rendered frame (dark/coloured blobs against the uniform ledge wall in the band
just below the crosshair row), turns the crosshair onto the nearest one with relative mouse yaw,
and taps the trigger once centred. With no bot in view it sweeps left/right. It uses only the real
action space (`env.encode` of mouse yaw/pitch + mouse_left), the pixels, and the player's own aim
angles from `state`; it knows no bot positions.
"""
import numpy as np

from vidyagym import STANDARD_NOOP_ACTION

YAW_LIMIT = 55.0
PITCH_TARGET = 0.8      # degrees; bots' chests sit just under the crosshair row
DEG_PER_UNIT = 0.55     # measured: command 2.0 -> ~1.1 deg of camera motion
HFOV = 90.0
BAND = (0.50, 0.545)    # rows (fraction of frame height) holding the ledge bots
TOL_DEG = 1.0


def find_bots(pixels):
    a = np.asarray(pixels).astype(np.float32)
    h, w, _ = a.shape
    r0, r1 = int(h * BAND[0]), int(h * BAND[1]) + 1
    band = a[r0:r1]
    med = np.median(band, axis=1, keepdims=True)
    dev = (np.abs(band - med).sum(axis=2) > 60).sum(axis=0)
    hot = dev >= 3
    blobs, c = [], 0
    while c < w:
        if hot[c]:
            s = c
            while c < w and hot[c]:
                c += 1
            if 2 <= c - s <= 12:
                blobs.append((s + c - 1) / 2.0)
        else:
            c += 1
    return blobs, w


class Teacher:
    def __init__(self, env=None):
        self.env = env
        self.n = 0
        self.dir = 1.0
        self.yaw0 = None

    def act(self, obs, info=None, env=None):
        env = env or self.env
        s = obs["state"]
        yaw, pitch = float(s["yaw"]), float(s["pitch"])
        if self.yaw0 is None:
            self.yaw0 = yaw
        self.n += 1
        blobs, w = find_bots(obs["pixels"])
        fire = 0
        if blobs:
            cx = min(blobs, key=lambda b: abs(b - w / 2))
            err = (cx - (w - 1) / 2) * HFOV / w            # + = target is to the right
            yaw_cmd = max(-8.0, min(8.0, err / DEG_PER_UNIT))
            fire = 1 if abs(err) < TOL_DEG else 0
        else:
            rel = yaw - self.yaw0
            if rel > YAW_LIMIT:
                self.dir = -1.0
            elif rel < -YAW_LIMIT:
                self.dir = 1.0
            yaw_cmd = -self.dir * 4.0                       # game yaw grows CCW (mouse left)
        pitch_cmd = max(-8.0, min(8.0, -(pitch - PITCH_TARGET) / DEG_PER_UNIT))
        return env.encode({**STANDARD_NOOP_ACTION, "mouse_left": fire, "yaw": yaw_cmd, "pitch": pitch_cmd})


def act(obs, info, env):
    t = getattr(env, "_vg_teacher", None)
    if t is None:
        t = env._vg_teacher = Teacher(env)
    return t.act(obs, info, env)


def make_policy(env):
    t = Teacher(env)
    return lambda obs: t.act(obs, None, env)
