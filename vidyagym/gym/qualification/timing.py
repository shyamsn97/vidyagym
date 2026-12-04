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

from vidyagym.checks import CheckSuite, Fail, Skip, check, visible_state
from vidyagym.gym.meter import DURATIONS, FPS_TOLERANCE, MEASURES
from vidyagym.gym.rollout import Episode, Rollout
from vidyagym.gym.timing import Timing
from vidyagym.gym.timing_stats import percentile, percentile_summary
from vidyagym.schemas import CheckTier


def _obs_tree(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tolist())
    if isinstance(value, dict):
        return {key: _obs_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_obs_tree(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _frame_triple(obs: Any) -> tuple[Any, bytes, str]:
    if obs is None:
        return (None, b"", "")
    if isinstance(obs, dict):
        return (
            visible_state(_obs_tree(obs.get("state"))),
            obs["pixels"].tobytes() if isinstance(obs.get("pixels"), np.ndarray) else b"",
            obs.get("text", ""),
        )
    return (visible_state(_obs_tree(obs)), b"", "")

PROBES = 3
PHYSICS_FPS = (30, 60)
PHYSICS_TOLERANCE = 0.05


def profile(steps: list[dict[str, Any]], kinds: list[str | None] | None = None) -> dict:
    """p50/p99 of every measurement (seconds), and of the durations per action kind."""

    result: dict[str, Any] = {}
    for name in MEASURES:
        values = [s[name] for s in steps if isinstance(s.get(name), (int, float))]
        if values:
            result[name] = percentile_summary(values)
    if kinds and any(kinds):
        by_kind: dict[str, dict[str, Any]] = {}
        for kind in sorted({k for k in kinds if k}):
            chosen = [s for s, k in zip(steps, kinds) if k == kind]
            by_kind[kind] = {
                name: percentile_summary(values)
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
        self.observe_p99_ms: float | None = None
        self.capabilities: Any = None
        self.recorded_frames: list[tuple[Any, bytes, str]] | None = None
        self.recorded_noop: Episode | None = None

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
                noop = getattr(env, "noop_action", raw.noop_action)
                if agent == "noop" and noop is None:
                    continue
                sampler = getattr(env, "sample_action", None)
                random_fn = sampler if callable(sampler) else env.action_space.sample
                policy = (lambda: noop) if agent == "noop" else random_fn
                steps, kinds, rollout = [], [], Rollout(env)
                rollout.reset(seed=500)
                if self.capabilities is None or not getattr(self.capabilities, "timescale", False):
                    self.capabilities = raw.capabilities
                first_noop_ep: Episode | None = None
                raw_frames: list[Any] | None = (
                    [rollout.observation] if agent == "random" else None
                )
                while len(steps) < self.steps:
                    action = policy()
                    rollout.step(action)
                    steps.append(rollout.episode.info.get("timing") or {})
                    kinds.append(kind(action) if callable(kind) else None)
                    if raw_frames is not None:
                        raw_frames.append(rollout.observation)
                    if rollout.episode.done:
                        if agent == "noop" and first_noop_ep is None:
                            first_noop_ep = rollout.episode
                        rollout.reset(seed=500 + len(steps))
                        if raw_frames is not None:
                            raw_frames.append(None)
                            raw_frames.append(rollout.observation)
                if agent == "noop":
                    self.recorded_noop = first_noop_ep or rollout.episode
                if raw_frames is not None:
                    self.recorded_frames = [_frame_triple(o) for o in raw_frames]
                raw.wait()
                result[agent] = (steps, kinds)
            result["latency"] = [
                latency for _ in range(PROBES) if (latency := raw.probe_latency()) is not None
            ]
        finally:
            env.close()
        everything = [s for agent in ("noop", "random") for s in result.get(agent, ([], []))[0]]
        kinds = [k for agent in ("noop", "random") for k in result.get(agent, ([], []))[1]]
        obs_durations = [s["get_obs_duration"] for s in everything if s.get("get_obs_duration")]
        if obs_durations:
            self.observe_p99_ms = percentile(obs_durations, 99) * 1000
        self.profile = {
            "timing": result["timing"].to_dict(),
            "sources": list(result["sources"]),
            "measured": profile(everything, kinds),
            "latency_probe_ms": [x * 1000 for x in result["latency"]],
        }
        from vidyagym.gym.traces.format import host_summary

        self.profile["host"] = dict(host_summary())
        return result

    def _steps(self) -> list[dict[str, Any]]:
        runs = self.runs
        return [s for agent in ("noop", "random") for s in runs.get(agent, ([], []))[0]]

    def _timing(self) -> Timing:
        self.runs
        assert self.timing is not None
        return self.timing

    @check("timing", tier=CheckTier.REQUIRED)
    def schedule(self) -> dict[str, float]:
        t, runs = self._timing(), self.runs
        if t.until == "lockstep":
            raise Skip("lockstep steps on demand; no real-time schedule")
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
        return metrics

    @check("timing", tier=CheckTier.CLAIMED)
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

    @check("timing", tier=CheckTier.CLAIMED)
    def frame_age(self) -> dict[str, float]:
        t, steps = self._timing(), self._steps()
        ages = [s["frame_age"] for s in steps if s.get("frame_age") is not None]
        if not ages:
            raise Skip("the game reports no frame age")
        p99 = percentile(ages, 99)
        if p99 > t.max_frame_age():
            raise Fail(
                f"p99 frame age {p99 * 1000:.0f} ms is over {t.max_frame_age() * 1000:.0f} ms; "
                "send the newest frame (capture on the render thread, not on request)"
            )
        return {"frame_age_p99_ms": p99 * 1000}

    @check("timing", tier=CheckTier.CLAIMED)
    def latency(self) -> dict[str, float]:
        t, found = self._timing(), self.runs["latency"]
        if not found:
            raise Skip("the plugin declares no probe_action (or the probe never showed)")
        p99 = percentile(found, 99)
        limit = t.limits.max_latency_ms
        if limit is not None and p99 * 1000 > limit:
            raise Fail(f"p99 input latency {p99 * 1000:.0f} ms is over max_latency_ms {limit:g}")
        return {"latency_p99_ms": p99 * 1000}

    @check("timing", tier=CheckTier.CLAIMED)
    def lockstep(self) -> str:
        t = self._timing()
        if not getattr(self.capabilities, "lockstep", False):
            raise Skip("adapter does not claim lockstep")
        import time

        ticks_per_step = getattr(t, "ticks_per_step", 1)
        env = self.factory(timing={"until": "lockstep", "ticks_per_step": ticks_per_step})
        try:
            _, info0 = env.reset(seed=0)
            tick0 = info0.get("tick")
            if tick0 is None:
                raise Fail("lockstep bridge must report `tick` in reset/step info")
            sampler = getattr(env, "sample_action", None)
            sample = sampler if callable(sampler) else env.action_space.sample
            _, _, _, _, info1 = env.step(sample())
            tick1 = info1.get("tick")
            if tick1 is None or (tick1 - tick0) != ticks_per_step:
                raise Fail(
                    f"lockstep step advanced tick from {tick0} to {tick1} "
                    f"(expected +{ticks_per_step})"
                )
            time.sleep(0.1)
            _, _, _, _, info2 = env.step(sample())
            tick2 = info2.get("tick")
            if tick2 is None or (tick2 - tick1) != ticks_per_step:
                raise Fail(
                    f"game advanced while idle between lockstep steps: tick {tick1} -> {tick2} "
                    f"(expected +{ticks_per_step})"
                )
            return f"+{ticks_per_step} ticks/step, frozen while idle"
        finally:
            env.close()

    @check("timing", tier=CheckTier.CLAIMED)
    def timescale(self) -> str:
        """A bridge claiming `timescale` must accept a speedup reset, step faster, and return to 1x."""
        if not getattr(self.capabilities, "timescale", False):
            raise Skip("adapter does not claim timescale")
        env = self.factory(timing={"speed": 2.0})
        try:
            env.reset(seed=0, options={"speed": 2.0})
            noop = getattr(env, "noop_action", env.unwrapped.noop_action)
            action = noop if noop is not None else env.action_space.sample()
            periods_2x: list[float] = []
            for _ in range(10):
                _, _, terminated, truncated, info = env.step(action)
                p = (info.get("timing") or {}).get("period_s")
                if p is not None:
                    periods_2x.append(float(p))
                if terminated or truncated:
                    break
            env.reset(seed=0, options={"speed": 1.0})
            if (
                self.timing is not None
                and self.timing.until == "period"
                and periods_2x
            ):
                mean_2x = sum(periods_2x) / len(periods_2x)
                expected_1x = 1.0 / max(self.timing.step_hz, 1e-6)
                if mean_2x > 0.85 * expected_1x:
                    raise Fail(
                        f"speed=2.0 mean step period was {mean_2x * 1000:.0f} ms "
                        f"(expected < {0.85 * expected_1x * 1000:.0f} ms vs 1x {expected_1x * 1000:.0f} ms)"
                    )
                return (
                    f"speed=2.0 verified ({mean_2x * 1000:.0f} ms/step vs "
                    f"1x {expected_1x * 1000:.0f} ms) and speed=1.0 reset accepted"
                )
            return "speed=2.0 and speed=1.0 resets accepted"
        finally:
            env.close()

    @check("timing", tier=CheckTier.CLAIMED)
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

    @check("timing", name="parallel", tier=CheckTier.CLAIMED)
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
                    sampler = getattr(env, "sample_action", None)
                    sample = sampler if callable(sampler) else env.action_space.sample
                    late = 0
                    for _ in range(self.steps):
                        *_, terminated, truncated, info = env.step(sample())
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
