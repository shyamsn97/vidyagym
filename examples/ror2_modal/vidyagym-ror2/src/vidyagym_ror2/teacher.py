"""Privileged scripted teacher: aims with exact enemy bearings from info["privileged"].

It acts only through the real STANDARD_ACTION_SPACE (keys, mouse buttons, yaw/pitch deltas).
"""

from __future__ import annotations

from typing import Any

YAW_MAX, PITCH_MAX = 30.0, 15.0
YAW_GAIN, PITCH_GAIN = 0.85, 0.85
# Mouse-up sign for pitch is set by `input.invert_pitch`; +pitch_err (target above) -> +pitch cmd.
PITCH_SIGN = 1.0


def _clip(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


def privileged(info: dict[str, Any]) -> dict[str, Any]:
    p = info.get("privileged")
    if p is None:
        p = (info.get("reset") or {}).get("privileged")
    return p or {}


class Teacher:
    def __init__(self, env: Any = None):
        self.t = 0

    def reset(self, info: Any = None) -> None:
        self.t = 0

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        self.t += 1
        a = {k: 0 for k in (
            "w", "a", "s", "d", "space", "shift", "ctrl", "alt", "tab", "esc", "enter", "e", "q",
            "r", "f", "g", "c", "x", "z", "v", "b", "1", "2", "3", "4", "5", "up", "down", "left",
            "right", "mouse_left", "mouse_right", "mouse_middle")}
        a["yaw"] = 0.0
        a["pitch"] = 0.0
        enemies = privileged(info).get("enemies") or []
        if not enemies:
            return a
        visible = [e for e in enemies if e.get("los")]
        tgt = min(visible or enemies, key=lambda e: e["dist"])
        yaw_err, pitch_err, dist = tgt["yaw_err"], tgt["pitch_err"], tgt["dist"]
        a["yaw"] = _clip(yaw_err * YAW_GAIN, YAW_MAX)
        a["pitch"] = _clip(pitch_err * PITCH_GAIN * PITCH_SIGN, PITCH_MAX)
        aligned = abs(yaw_err) < 10.0 and abs(pitch_err) < 10.0
        a["mouse_left"] = int(aligned and tgt.get("los", False) and dist < 45)
        if not tgt.get("los") or dist > 22:
            a["w"] = 1
        elif dist < 9:
            a["s"] = 1
        else:
            a["a" if (self.t // 12) % 2 == 0 else "d"] = 1
        if len(visible) >= 3 and dist < 14 and self.t % 40 == 0:
            a["shift"] = 1
        return a


def act(obs: Any, info: dict[str, Any], env: Any = None) -> dict[str, Any]:
    global _T
    try:
        _T
    except NameError:
        _T = Teacher()
    return _T.act(obs, info)
