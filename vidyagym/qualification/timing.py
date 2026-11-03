"""Qualification's timing stage: does the environment keep its real-time schedule here?

| Check | Passes when |
|---|---|
| `schedule` | at most `max_late_fraction` of steps are late, under a do-nothing and a random agent; with
  `until: ready` no step is shorter than a period |
| `frame_rate` | the game's frame rate is at least `min_fps`, and with frame counters a new frame
  arrives on 99% of steps |
| `frame_age` | p99 `frame_age` is at most `max_frame_age_ms` (default: a period) |
| `latency` | the plugin's `probe_action` shows up on screen, p99 within `max_latency_ms` if set |
| `observe_is_latest` | `observe` answers in at most a quarter period (it never waits for a frame) |
| `fps_dependent_physics` | the plugin's `physics_probe(env)` gives the same outcome at two `fps_cap`s |
| `parallel` | with `parallel=N`, N environments at once still keep the schedule |
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import cached_property
from typing import Any

import numpy as np

from vidyagym.checks import CheckSuite, Fail, Skip, check
from vidyagym.rollout import Rollout
from vidyagym.runtime.meter import DURATIONS, FPS_TOLERANCE, MEASURES
from vidyagym.runtime.timing import Timing

OBSERVE_SHARE = 0.25
PROBES = 3
PHYSICS_FPS = (30, 60)
PHYSICS_TOLERANCE = 0.05


def percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
        "n": float(len(values)),
    }


def profile(steps: list[dict[str, Any]], kinds: list[str | None] | None = None) -> dict:
    """p50/p99 of every measurement (seconds), and of the durations per action kind."""

    result: dict[str, Any] = {}
    for name in MEASURES:
        values = [s[name] for s in steps if isinstance(s.get(name), (int, float))]
        if values:
            result[name] = percentiles(values)
    if kinds and any(kinds):
        by_kind: dict[str, dict[str, Any]] = {}
        for kind in sorted({k for k in kinds if k}):
            chosen = [s for s, k in zip(steps, kinds) if k == kind]
            by_kind[kind] = {
                name: percentiles(values)
                for name in DURATIONS
                if (values := [s[name] for s in chosen if isinstance(s.get(name), (int, float))])
            }
        result["by_action_kind"] = by_kind
    return result


class TimingChecks(CheckSuite):
    """`factory` makes the environment; `steps` per agent; `parallel` environments at once."""

    def __init__(
        self,
        factory: Callable[..., Any],
        *,
        steps: int = 60,
        parallel: int = 0,
        plugin: Any = None,
    ):
        self.factory = factory
        self.steps = steps
        self.parallel = parallel
        self.plugin = plugin
        self.timing: Timing | None = None
        self.profile: dict[str, Any] | None = None

    @cached_property
    def runs(self) -> dict[str, Any]:
        """Timing of every step under a do-nothing agent, then a random agent."""

        env = self.factory()
        try:
            raw = env.unwrapped
            self.timing = raw.timing_config
            kind = getattr(raw.task, "action_kind", None)
            result: dict[str, Any] = {"timing": raw.timing_config, "sources": raw.timing_sources}
            for agent in ("noop", "random"):
                noop = raw.noop_action
                if agent == "noop" and noop is None:
                    continue
                policy = (lambda: noop) if agent == "noop" else env.action_space.sample
                steps, kinds, rollout = [], [], Rollout(env)
                rollout.reset(seed=500)
                while len(steps) < self.steps:
                    action = policy()
                    rollout.step(action)
                    steps.append(rollout.episode.info.get("timing") or {})
                    kinds.append(kind(action) if callable(kind) else None)
                    if rollout.episode.done:
                        rollout.reset(seed=500 + len(steps))
                raw.wait()
                result[agent] = (steps, kinds)
            result["latency"] = [
                latency for _ in range(PROBES) if (latency := raw.probe_latency()) is not None
            ]
        finally:
            env.close()
        everything = [s for agent in ("noop", "random") for s in result.get(agent, ([], []))[0]]
        kinds = [k for agent in ("noop", "random") for k in result.get(agent, ([], []))[1]]
        self.profile = {
            "timing": result["timing"].to_dict(),
            "sources": list(result["sources"]),
            "measured": profile(everything, kinds),
            "latency_probe_ms": [x * 1000 for x in result["latency"]],
        }
        from vidyagym.package.traces import host_summary

        self.profile["host"] = dict(host_summary())
        return result

    def _steps(self) -> list[dict[str, Any]]:
        runs = self.runs
        return [s for agent in ("noop", "random") for s in runs.get(agent, ([], []))[0]]

    def _timing(self) -> Timing:
        self.runs
        assert self.timing is not None
        return self.timing

    @check("timing")
    def schedule(self) -> dict[str, float]:
        t, runs = self._timing(), self.runs
        metrics: dict[str, float] = {}
        for agent in ("noop", "random"):
            if agent not in runs:
                continue
            steps = runs[agent][0]
            late = sum(bool(s.get("late")) for s in steps) / max(len(steps), 1)
            metrics[f"{agent}_late_fraction"] = late
            periods = [s["time_step_duration"] for s in steps if s.get("time_step_duration")]
            if periods:
                metrics[f"{agent}_mean_period_ms"] = float(np.mean(periods)) * 1000
            if t.until == "period" and late > t.limits.max_late_fraction:
                raise Fail(
                    f"{late:.1%} of steps under the {agent} agent were late (max "
                    f"{t.limits.max_late_fraction:.1%}) at step_hz {t.step_hz:g}; lower step_hz "
                    "(`vidyagym timing calibrate`) or make act/observe faster"
                )
            if t.until == "ready" and periods and min(periods) < t.period - 0.005:
                raise Fail(
                    f"a step under the {agent} agent lasted {min(periods) * 1000:.0f} ms, under "
                    f"one period ({t.period * 1000:.0f} ms)"
                )
        return metrics

    @check("timing")
    def frame_rate(self) -> dict[str, float]:
        t, steps = self._timing(), self._steps()
        intervals = [s["frame_interval"] for s in steps if s.get("frame_interval")]
        if not intervals:
            raise Skip("the game reports no frame interval (claim frame_times to check it)")
        fps = len(intervals) / sum(intervals)
        if fps < (1 - FPS_TOLERANCE) * t.min_fps():
            raise Fail(
                f"the game renders {fps:.1f} fps, under min_fps {t.min_fps():g} "
                f"({t.min_fps() / t.step_hz:g} x step_hz {t.step_hz:g}); lower step_hz"
            )
        counted = [s["distinct_frames"] for s in steps if s.get("distinct_frames") is not None]
        if counted and t.until == "period":
            fresh = sum(1 for n in counted if n >= 1) / len(counted)
            if fresh < 0.99:
                raise Fail(f"only {fresh:.1%} of steps saw a new frame (need 99%)")
        return {"fps": fps}

    @check("timing")
    def frame_age(self) -> dict[str, float]:
        t, steps = self._timing(), self._steps()
        ages = [s["frame_age"] for s in steps if s.get("frame_age") is not None]
        if not ages:
            raise Skip("the game reports no frame age")
        p99 = float(np.percentile(ages, 99))
        if p99 > t.max_frame_age():
            raise Fail(
                f"p99 frame age {p99 * 1000:.0f} ms is over {t.max_frame_age() * 1000:.0f} ms; "
                "send the newest frame (capture on the render thread, not on request)"
            )
        return {"frame_age_p99_ms": p99 * 1000}

    @check("timing")
    def latency(self) -> dict[str, float]:
        t, found = self._timing(), self.runs["latency"]
        if not found:
            raise Skip("the plugin declares no probe_action (or the probe never showed)")
        p99 = float(np.percentile(found, 99))
        limit = t.limits.max_latency_ms
        if limit is not None and p99 * 1000 > limit:
            raise Fail(f"p99 input latency {p99 * 1000:.0f} ms is over max_latency_ms {limit:g}")
        return {"latency_p99_ms": p99 * 1000}

    @check("timing")
    def observe_is_latest(self) -> dict[str, float]:
        t, steps = self._timing(), self._steps()
        if t.until == "ready":
            raise Skip("until: ready waits for the game in observe by design")
        durations = [s["get_obs_duration"] for s in steps if s.get("get_obs_duration")]
        if not durations:
            raise Skip("no observe timings")
        p99 = float(np.percentile(durations, 99))
        if p99 > OBSERVE_SHARE * t.period:
            raise Fail(
                f"p99 observe takes {p99 * 1000:.1f} ms, over {OBSERVE_SHARE:.0%} of the "
                f"{t.period * 1000:.0f} ms period; reply with the newest frame instead of "
                "waiting for one"
            )
        return {"get_obs_p99_ms": p99 * 1000}

    @check("timing")
    def fps_dependent_physics(self) -> str:
        probe = getattr(self.plugin, "physics_probe", None)
        if not callable(probe):
            raise Skip("the plugin declares no physics_probe(env)")
        outcomes = []
        for fps in PHYSICS_FPS:
            env = self.factory(timing={"fps_cap": fps})
            try:
                outcomes.append(float(probe(env)))
            finally:
                env.close()
        low, high = outcomes
        if abs(low - high) > PHYSICS_TOLERANCE * max(abs(low), abs(high), 1e-9):
            raise Fail(
                f"physics_probe gave {low:.4g} at {PHYSICS_FPS[0]} fps and {high:.4g} at "
                f"{PHYSICS_FPS[1]} fps: the game's physics depend on its frame rate, so set "
                "timing.fps_cap in vidyagym.yaml to make runs comparable across machines"
            )
        return f"{low:.4g} at {PHYSICS_FPS[0]} fps, {high:.4g} at {PHYSICS_FPS[1]} fps"

    @check("timing", name="parallel")
    def parallel_instances(self) -> dict[str, float]:
        if self.parallel < 2:
            raise Skip("pass parallel=N (N >= 2) to check N environments at once")
        t = self._timing()
        results: list[float | Exception] = [0.0] * self.parallel

        def run(index: int) -> None:
            try:
                env = self.factory(instance=index)
                try:
                    env.reset(seed=index)
                    late = 0
                    for _ in range(self.steps):
                        *_, terminated, truncated, info = env.step(env.action_space.sample())
                        late += bool(info.get("timing", {}).get("late"))
                        if terminated or truncated:
                            env.reset(seed=index)
                    results[index] = late / self.steps
                finally:
                    env.close()
            except Exception as exc:
                results[index] = exc

        threads = [threading.Thread(target=run, args=(i,)) for i in range(self.parallel)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            raise Fail(f"an instance failed: {type(errors[0]).__name__}: {errors[0]}")
        worst = max(float(r) for r in results)  # type: ignore[arg-type]
        if t.until == "period" and worst > t.limits.max_late_fraction:
            raise Fail(
                f"with {self.parallel} instances, {worst:.1%} of one instance's steps were late"
            )
        return {"instances": float(self.parallel), "worst_late_fraction": worst}
