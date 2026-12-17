"""Per-step timing measurements and the limits they are checked against.

The six durations, their names and the Polyak averages come from rtgym's benchmarks (see
vidyagym/vendor/rtgym). Durations are in seconds.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from vidyagym.gym.timing import Timing

DURATIONS = (
    "inference_duration",
    "join_duration",
    "send_control_duration",
    "get_obs_duration",
    "step_duration",
    "time_step_duration",
)
"""rtgym's names: the agent's thinking time, waiting for the period to end, the `act` call, the
`observe` call, all of `step()`, and the actual period length."""
MEASURES = (
    *DURATIONS,
    "frame_age",
    "frame_interval",
    "distinct_frames",
    "obs_age",
    "latency",
)
"""Also: how old the frame was when read and when `step()` returned it, the game's time between
frames, new frames since the previous step, and the probe's action-to-effect time."""
FIELDS = (*MEASURES, "late")
FPS_TOLERANCE = 0.05
"""A game held at its nominal rate measures a little under it (frame-time jitter), so the
frame rate may fall this far (as a fraction) below `min_fps`."""
LATENCY_TOLERANCE = 0.25
"""With `latency_ms`, an `obs_age` this far off the target (as a fraction) counts against it."""


class Meter:
    def __init__(self, timing: Timing):
        self.timing = timing
        self.window: deque[dict[str, Any]] = deque(maxlen=timing.limits.window)
        self.averages: dict[str, tuple[float, float]] = {}
        self.trace: list[dict[str, Any]] = []
        self.steps = 0
        self.late = 0
        self.latency: float | None = None
        self.violations: list[str] = []

    def begin_episode(self) -> None:
        """Limits are judged per episode, so a saved episode can be re-checked on its own;
        averages and counts carry on."""

        self.window.clear()
        self.violations = []

    def record(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Add one step's measurements (missing ones are None); returns `info["timing"]`."""

        step = {name: sample.get(name) for name in MEASURES}
        step["latency"] = self.latency
        step["late"] = bool(sample.get("late"))
        self.steps += 1
        self.late += step["late"]
        self.window.append(step)
        for name in MEASURES:
            if isinstance(step[name], (int, float)):
                self._average(name, float(step[name]))
        self.violations = self._violations()
        step["ok"] = not self.violations
        if self.violations:
            step["violations"] = list(self.violations)
        if self.timing.benchmark == "trace":
            self.trace.append(dict(step))
        return step

    def _average(self, name: str, value: float) -> None:
        if name not in self.averages:
            self.averages[name] = (value, 0.0)
            return
        average, deviation = self.averages[name]
        delta = value - average
        k = self.timing.smoothing
        self.averages[name] = (average + k * delta, deviation + k * (abs(delta) - deviation))

    def _violations(self) -> list[str]:
        t, steps = self.timing, list(self.window)
        budget = t.limits.max_late_fraction * t.limits.window
        found = []

        def over(name: str, limit: float | None) -> bool:
            if limit is None:
                return False
            count = sum(1 for s in steps if s[name] is not None and s[name] > limit)
            return count > budget

        if t.until == "period" and sum(s["late"] for s in steps) > budget:
            found.append("late")
        if over("inference_duration", t.max_inference()):
            found.append("inference")
        if over("frame_age", t.max_frame_age()):
            found.append("frame_age")
        minimum = t.min_fps()
        if minimum is not None:
            intervals = [s["frame_interval"] for s in steps if s["frame_interval"]]
            if intervals and len(intervals) / sum(intervals) < (1 - FPS_TOLERANCE) * minimum:
                found.append("fps")
        limit = t.limits.max_latency_ms
        if self.latency is not None and limit is not None and self.latency * 1000 > limit:
            found.append("latency")
        if t.latency_ms is not None:
            target = t.latency_ms / 1000
            off = sum(
                1
                for s in steps
                if s["obs_age"] is not None
                and abs(s["obs_age"] - target) > LATENCY_TOLERANCE * target
            )
            if off > budget:
                found.append("latency_target")
        return found

    @property
    def ok(self) -> bool:
        return not self.violations

    def summary(self) -> dict[str, Any]:
        """`(average, average deviation)` per measurement, as rtgym's `benchmarks()`, plus
        counts and the limits verdict."""

        result: dict[str, Any] = {name: self.averages.get(name) for name in MEASURES}
        result.update(
            steps=self.steps,
            late_fraction=self.late / self.steps if self.steps else 0.0,
            ok=self.ok,
            violations=list(self.violations),
        )
        return result
