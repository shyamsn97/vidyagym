"""Scripted teacher: aim at the nearest live bot and fire, using the real host action space.

Privileged input: `info["bot_targets"]` from the bridge (per-slot pitch/yaw error to the bot's chest).
The student never sees it; only the observation does. The camera gain (sign and scale of
yaw/pitch action -> view change) is estimated online from the observed view, so the teacher does not
assume a mouse convention.
"""

from vidyagym.gym.input_space import STANDARD_NOOP_ACTION

YAW_MAX, PITCH_MAX = 30.0, 15.0
FIRE_TOL_DEG = 1.5


class Teacher:
    def __init__(self, env=None):
        self.reset()

    def reset(self, info=None):
        self.gain = [1.0, 1.0]  # view degrees per action unit: [yaw, pitch]
        self.prev = None  # (yaw, pitch, cmd_yaw, cmd_pitch)

    def _learn(self, yaw, pitch):
        if self.prev is None:
            return
        py, pp, cy, cp = self.prev
        for i, (d, c) in enumerate(((((yaw - py) + 180) % 360 - 180, cy), (pitch - pp, cp))):
            if abs(c) > 2.0:
                g = d / c
                if 0.05 < abs(g) < 20:
                    self.gain[i] = 0.5 * self.gain[i] + 0.5 * g

    def act(self, obs, info):
        st = obs["state"]
        yaw, pitch = float(st["yaw"]), float(st["pitch"])
        self._learn(yaw, pitch)
        action = dict(STANDARD_NOOP_ACTION)
        live = [t for t in (info or {}).get("bot_targets", []) if t["alive"]]
        if not live:
            self.prev = (yaw, pitch, 0.0, 0.0)
            return action
        t = min(live, key=lambda t: abs(t["yaw_err"]) + abs(t["pitch_err"]))
        cy = max(-YAW_MAX, min(YAW_MAX, t["yaw_err"] / self.gain[0]))
        cp = max(-PITCH_MAX, min(PITCH_MAX, t["pitch_err"] / self.gain[1]))
        action["yaw"], action["pitch"] = cy, cp
        if abs(t["yaw_err"]) < FIRE_TOL_DEG and abs(t["pitch_err"]) < FIRE_TOL_DEG:
            action["mouse_left"] = 1
        self.prev = (yaw, pitch, cy, cp)
        return action


def act(obs, info, env=None):
    global _T
    return _T.act(obs, info)


_T = Teacher()
