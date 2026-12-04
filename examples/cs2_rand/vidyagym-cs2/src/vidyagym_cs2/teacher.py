"""Privileged scripted teacher: aims at the nearest bot using the bridge's exact bot positions.

It reads `info["privileged"]` (never part of the student's observation) but acts only through the
real action space: relative mouse yaw/pitch and the left mouse button, encoded by `env.encode`.
"""

from vidyagym import STANDARD_NOOP_ACTION

from .tasks import AIM_Z_OFFSET, angle_to, wrap

FIRE_ERR_DEG = 1.6


def _priv(info):
    info = info or {}
    priv = info.get("privileged")
    if priv is None:
        priv = (info.get("reset") or {}).get("privileged")
    return priv


MOUSE_GAIN = 0.97  # measured: a +10 deg mouse command turns the view ~9.7 deg
LAG_STEPS = 1  # the state shows a mouse command one decision after it was sent


def _tables(env):
    """The yaw/pitch bin tables of the discretized action space (None if not discretized)."""
    while env is not None:
        table = getattr(getattr(env, "map", None), "tables", None)
        if table:
            return table
        env = getattr(env, "env", None)
    return None


def _snap(tables, key, value):
    if not tables or key not in tables:
        return value
    return float(min(tables[key], key=lambda b: abs(b - value)))


class Teacher:
    """Stateful: remembers the turn it already commanded but the observation does not show yet."""

    def __init__(self):
        self.reset()

    def reset(self, info=None):
        self.pending = []
        self.fired_last = False

    def act(self, obs, info, env=None):
        state = obs["state"] if isinstance(obs, dict) and "state" in obs else obs
        if float(state["time"]) < 0.5:
            self.reset()
        priv = _priv(info)
        action = dict(STANDARD_NOOP_ACTION)
        yaw_cmd = pitch_cmd = 0.0
        if priv and priv.get("bots") and priv.get("eye"):
            p_yaw = sum(c[0] for c in self.pending)
            p_pitch = sum(c[1] for c in self.pending)
            cur_pitch = float(state["pitch"]) + MOUSE_GAIN * p_pitch
            cur_yaw = float(state["yaw"]) - MOUSE_GAIN * p_yaw  # mouse right lowers CS2 yaw
            best = None
            for bot in priv["bots"]:
                tgt = list(bot["eye"])
                tgt[2] -= AIM_Z_OFFSET
                pitch, yaw = angle_to(priv["eye"], tgt)
                dyaw, dpitch = wrap(yaw - cur_yaw), pitch - cur_pitch
                err = (dyaw**2 + dpitch**2) ** 0.5
                if best is None or err < best[0]:
                    best = (err, dyaw, dpitch)
            err, dyaw, dpitch = best
            yaw_cmd = -dyaw / MOUSE_GAIN
            pitch_cmd = dpitch / MOUSE_GAIN
            # Pulse the trigger: a held button stops producing shots, a fresh press each other step does.
            fire = err < FIRE_ERR_DEG and not self.fired_last
            action["mouse_left"] = 1 if fire else 0
            self.fired_last = fire
        tables = _tables(env)
        yaw_cmd = _snap(tables, "yaw", max(-30.0, min(30.0, yaw_cmd)))  # what is really sent
        pitch_cmd = _snap(tables, "pitch", max(-15.0, min(15.0, pitch_cmd)))
        action["yaw"], action["pitch"] = yaw_cmd, pitch_cmd
        self.pending = (self.pending + [(yaw_cmd, pitch_cmd)])[-LAG_STEPS:]
        return env.encode(action)


_default = Teacher()


def act(obs, info, env):
    return _default.act(obs, info, env)
