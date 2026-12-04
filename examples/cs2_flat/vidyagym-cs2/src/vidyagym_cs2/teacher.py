"""Privileged scripted teacher: aims with exact bot positions from info["privileged"], acts only
through the real action space (mouse_left + yaw/pitch deltas)."""

from .tasks import angle_to

YAW_GAIN, PITCH_GAIN = 0.8, 0.8
FIRE_TOL_DEG = 1.0
SIGN_YAW = -1.0  # positive action yaw turns right = decreasing Source yaw
SIGN_PITCH = 1.0  # positive action pitch looks down = increasing Source pitch


class Teacher:
    def __init__(self, env=None):
        self.target = None

    def reset(self, info=None):
        self.target = None

    def act(self, obs, info):
        state = obs["state"] if "state" in obs else obs
        bots = [b for b in (info.get("privileged") or {}).get("bots", []) if b.get("alive_est", True)]
        action = {"yaw": 0.0, "pitch": 0.0, "mouse_left": 0}
        if not bots:
            return action
        best, be = None, 1e9
        for b in bots:
            ye, pe = angle_to(state, b["pos"])
            e = abs(ye) + abs(pe)
            if e < be:
                best, be, bye, bpe = b, e, ye, pe
        action["yaw"] = float(SIGN_YAW * YAW_GAIN * bye)
        action["pitch"] = float(SIGN_PITCH * PITCH_GAIN * bpe)
        action["mouse_left"] = int((bye ** 2 + bpe ** 2) ** 0.5 < FIRE_TOL_DEG)
        return action


def act(obs, info, env=None):
    return Teacher().act(obs, info)
