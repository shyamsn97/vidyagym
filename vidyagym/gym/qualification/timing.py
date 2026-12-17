"""Qualification's timing stage: does the environment keep its real-time schedule here?

| Check | Passes when |
|---|---|
| `schedule` | at most `max_late_fraction` of steps are late, under a do-nothing and a random agent; with
  `until: ready` no step is shorter than a period |
| `frame_rate` | enforce `min_fps` when set; only period mode defaults to 3 x step_hz
  and requires a new frame on 99% of measured steps |
| `frame_age` | p99 `frame_age` is at most `max_frame_age_ms` (default: a period) |
| `latency` | the plugin's `probe_action` shows up on screen, p99 within `max_latency_ms` if set |
| `observe_is_latest` | `observe` answers in at most a quarter period (it never waits for a frame) |
| `fps_dependent_physics` | the plugin's `physics_probe(env)` gives the same outcome at two `fps_cap`s |
| `parallel` | with `parallel=N`, N environments at once still keep the schedule |
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from vidyagym.checks import CheckSpec, CheckSuite, Fail, Skip, check, visible_state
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
        if "pixels" not in obs and "state" not in obs and obs:
            first = next(iter(obs.values()))
            if isinstance(first, dict):
                obs = first
        return (
            visible_state(_obs_tree(obs.get("state"))),
            obs["pixels"].tobytes() if isinstance(obs.get("pixels"), np.ndarray) else b"",
            obs.get("text", ""),
        )
    return (visible_state(_obs_tree(obs)), b"", "")

PROBES = 3
PHYSICS_FPS = (30, 60)
PHYSICS_TOLERANCE = 0.05
PARITY_SPEED_LADDER: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 32.0)
_CLOCK_KEYS: frozenset[str] = frozenset(
    {
        "tick",
        "ticks",
        "time",
        "sim_t",
        "sim_time",
        "game_time",
        "wall_t",
        "wall_t_s",
        "t_s",
        "step",
        "steps",
        "frame",
        "frames",
        "elapsed",
        "elapsed_s",
    }
)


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


def _extract_numeric_state(obs: Any) -> np.ndarray | None:
    """Flatten observable numeric state (excluding RGB pixels) for simulation-progress parity."""
    vals: list[float] = []

    def _collect(v: Any) -> None:
        if isinstance(v, bool):
            vals.append(1.0 if v else 0.0)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            f = float(v)
            if math.isfinite(f):
                vals.append(f)
        elif isinstance(v, np.ndarray):
            if v.ndim == 3 and v.dtype == np.uint8:
                return
            flat = v.astype(np.float64, copy=False).ravel()
            vals.extend(float(x) for x in flat if math.isfinite(float(x)))
        elif isinstance(v, Mapping):
            for k in sorted(v.keys(), key=str):
                if k in ("pixels", "text") or str(k).lower() in _CLOCK_KEYS:
                    continue
                _collect(v[k])
        elif isinstance(v, (list, tuple)):
            for item in v:
                _collect(item)

    _collect(obs)
    if not vals:
        return None
    return np.asarray(vals, dtype=np.float64)


def _iter_info_candidates(info: Any):
    if not isinstance(info, Mapping):
        return
    common = info.get("__common__")
    for candidate in (
        info,
        common,
        info.get("reset"),
        common.get("reset") if isinstance(common, Mapping) else None,
    ):
        if isinstance(candidate, Mapping):
            yield candidate
    for key, val in info.items():
        if key not in ("__common__", "reset") and isinstance(val, Mapping):
            yield val
            nested_reset = val.get("reset")
            if isinstance(nested_reset, Mapping):
                yield nested_reset


def _extract_sim_t(info: Any) -> float | None:
    for candidate in _iter_info_candidates(info):
        for key in ("sim_t", "game_time", "sim_time"):
            val = candidate.get(key)
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                f = float(val)
                if math.isfinite(f):
                    return f
    return None


def step_costs_ms(info: dict) -> dict[str, float]:
    """Host timings overlap: RPC and capture are components of observe, not extra costs."""
    common = info.get("__common__", info)
    timing = common.get("timing") or {}
    costs = {}
    for label, key in (
        ("act", "send_control_duration"), ("observe", "get_obs_duration"),
        ("observe_rpc", "observe_rpc_duration"), ("capture_resize", "capture_duration"),
        ("step", "step_duration"),
    ):
        value = timing.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            costs[label] = value * 1000
    native = common.get("native_timing_ms")
    if isinstance(native, Mapping):
        for key in ("simulation", "render", "state"):
            value = native.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                costs[f"native_{key}"] = value
    return costs


def summarize_costs(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        key: percentile_summary([s[key] for s in samples if key in s])
        for key in sorted({k for s in samples for k in s})
    }


def _extract_pixels(obs: Any) -> np.ndarray | None:
    if isinstance(obs, np.ndarray) and obs.ndim == 3 and obs.size > 0:
        return np.asarray(obs[..., :3], dtype=np.uint8)
    if isinstance(obs, Mapping):
        px = obs.get("pixels")
        if isinstance(px, np.ndarray) and px.ndim == 3 and px.size > 0:
            return np.asarray(px[..., :3], dtype=np.uint8)
        for v in obs.values():
            found = _extract_pixels(v)
            if found is not None:
                return found
    return None


def _extract_tick(info: Any) -> int | None:
    for candidate in _iter_info_candidates(info):
        t = candidate.get("tick")
        if isinstance(t, (int, np.integer)) and not isinstance(t, bool):
            return int(t)
    return None


def _is_done_flag(flag: Any) -> bool:
    if isinstance(flag, Mapping):
        return bool(flag.get("__all__", any(bool(v) for v in flag.values())))
    return bool(flag)


def _try_load_teacher(env: Any, env_id: str | None) -> Any | None:
    try:
        from vidyagym.gym.policies.loader import load_teacher

        return load_teacher("auto", env_id or "", env)
    except Exception:
        return None


def _run_speed_probe(
    env: Any,
    speed: float,
    *,
    seed: int,
    max_steps: int,
    max_wall_s: float,
    env_id: str | None,
    use_teacher: bool,
    recorded_actions: list[Any] | None = None,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed, options={"speed": float(speed)})
    teacher_fn = _try_load_teacher(env, env_id) if use_teacher else None
    if teacher_fn is not None:
        reset_fn = getattr(teacher_fn, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn(obs, info)
            except TypeError:
                reset_fn()

    agents = tuple(getattr(env.unwrapped, "agents", ("agent_0",)))
    noop = getattr(env, "noop_action", getattr(env.unwrapped, "noop_action", None))
    if teacher_fn is None and recorded_actions is None:
        try:
            env.action_space.seed(seed)
        except Exception:
            pass
    if recorded_actions is not None:
        # An environment may mutate its input; keep the measured baseline intact.
        recorded_actions = deepcopy(recorded_actions)
    state0 = _extract_numeric_state(obs)
    tick0 = _extract_tick(info)
    sim_t0 = _extract_sim_t(info)
    px0 = _extract_pixels(obs)
    ref_shape = tuple(px0.shape) if px0 is not None else None
    hashes: set[str] = set()
    if px0 is not None:
        hashes.add(hashlib.blake2b(px0.tobytes(), digest_size=8).hexdigest())
    frames_observed = int(px0 is not None)
    last_frame = px0

    periods: list[float] = []
    costs: list[dict[str, float]] = []
    actions_taken: list[Any] = []
    sources: set[str] = set()
    total_reward = 0.0
    steps = 0
    nan_detected = False
    state_last = state0
    tick_last = tick0
    sim_t_last = sim_t0
    endpoint = end_tick = end_sim = None
    t0 = time.monotonic()

    while steps < max_steps and (time.monotonic() - t0) < max_wall_s:
        began = time.monotonic()
        if teacher_fn is not None:
            source = "teacher"
            act = teacher_fn(obs, info, env.unwrapped)
            if len(agents) == 1 and (not isinstance(act, Mapping) or agents[0] not in act):
                act = {agents[0]: act}
        elif recorded_actions is not None and steps < len(recorded_actions):
            source = "replay"
            act = recorded_actions[steps]
        else:
            try:
                source = "sampled"
                act = env.action_space.sample()
            except Exception:
                source = "noop"
                act = noop

        decided = time.monotonic()
        # Freeze reused policy buffers before step; compare only after timing.
        actions_taken.append(deepcopy(act))
        obs, rew, terminated, truncated, info = env.step(act)
        end = time.monotonic()
        sources.add(source)
        sample = step_costs_ms(info)
        sample["decision"] = (end - began) * 1000
        if teacher_fn is not None:
            sample["teacher"] = (decided - began) * 1000
        costs.append(sample)
        if _is_done_flag(truncated):
            common = info.get("__common__", info)
            if common.get("error") or common.get("truncation_reason") not in (None, "time_limit"):
                raise Fail(f"speed={speed:g} step {steps + 1}: {common.get('error') or common['truncation_reason']}")
        steps += 1
        step_r = (
            sum(float(v) for v in rew.values())
            if isinstance(rew, Mapping)
            else float(rew)
        )
        if not math.isfinite(step_r):
            nan_detected = True
            endpoint = end_tick = end_sim = None
            break
        total_reward += step_r

        common = info.get("__common__", info) if isinstance(info, Mapping) else {}
        p = (common.get("timing") or {}).get("period_s") if isinstance(common, Mapping) else None
        if p is not None:
            periods.append(float(p))
        endpoint = _extract_numeric_state(obs)
        if endpoint is not None:
            state_last = endpoint
        end_tick = _extract_tick(info)
        if end_tick is not None:
            tick_last = end_tick
        end_sim = _extract_sim_t(info)
        if end_sim is not None:
            sim_t_last = end_sim
        px = _extract_pixels(obs)
        if px is not None:
            if ref_shape is None:
                ref_shape = tuple(px.shape)
            if tuple(px.shape) == ref_shape:
                hashes.add(hashlib.blake2b(px.tobytes(), digest_size=8).hexdigest())
                frames_observed += 1
                last_frame = px
            else:
                last_frame = None
        if _is_done_flag(terminated) or _is_done_flag(truncated):
            break

    wall_s = max(time.monotonic() - t0, 1e-6)
    state_disp: float | None = None
    if state0 is not None and state_last is not None and state0.shape == state_last.shape:
        state_disp = float(np.linalg.norm(state_last - state0))
    tick_delta: int | None = None
    if tick0 is not None and tick_last is not None and tick_last >= tick0:
        tick_delta = int(tick_last - tick0)
    sim_t_delta: float | None = None
    if sim_t0 is not None and sim_t_last is not None and sim_t_last >= sim_t0:
        sim_t_delta = float(sim_t_last - sim_t0)

    return {
        "speed": float(speed),
        "steps": steps,
        "wall_s": wall_s,
        "wall_sps": steps / wall_s,
        # Parity historically uses the last available sample. Never present a
        # partial clock delta as progress over the entire measured wall interval.
        "sim_per_wall": sim_t_delta / wall_s if sim_t_delta is not None and end_sim is not None else None,
        "cost_ms": summarize_costs(costs),
        "mean_period_s": (sum(periods) / len(periods)) if periods else None,
        "total_reward": total_reward,
        "nan_detected": nan_detected,
        "state_disp": state_disp,
        "endpoint": endpoint,
        "tick_delta": tick_delta,
        "sim_t_delta": sim_t_delta,
        "end_tick": end_tick,
        "frames_observed": frames_observed,
        "distinct_frames": len(hashes),
        "has_pixels": ref_shape is not None,
        "frame_coherent": (ref_shape is None) or (last_frame is not None),
        "last_frame": last_frame,
        "used_teacher": teacher_fn is not None,
        "input_source": "+".join(sorted(sources)) or None,
        "actions": actions_taken,
    }


def _probe_measurements(probe: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Report actual game time independently of the period/steps-per-second gate."""
    rate, base_rate = probe["sim_per_wall"], baseline["sim_per_wall"]
    row = {
        "speed": probe["speed"],
        "requested_speed": probe["speed"],
        "steps": probe["steps"],
        "wall_s": probe["wall_s"],
        "wall_sps": round(probe["wall_sps"], 2),
        "tick_delta": probe["tick_delta"] if probe["end_tick"] is not None else None,
        "sim_t_delta": probe["sim_t_delta"] if rate is not None else None,
        "sim_per_wall": rate,
        "baseline_gain": rate / base_rate if rate is not None and base_rate else None,
        "distinct_frames": probe["distinct_frames"],
        "frames_observed": probe["frames_observed"],
        "cost_ms": probe["cost_ms"],
        "input_source": probe["input_source"],
    }
    if probe is not baseline:
        row["actions_match"] = (
            _obs_tree(probe["actions"]) == _obs_tree(baseline["actions"])
            if probe["steps"] or baseline["steps"] else None
        )
    return row


def _endpoint_differences(
    baseline: np.ndarray | None, endpoint: np.ndarray | None,
) -> list[dict] | None:
    """Largest final-state gaps, indexed in the same non-clock vector as displacement."""
    if baseline is None or endpoint is None or baseline.shape != endpoint.shape:
        return None
    gaps = np.abs(endpoint - baseline)
    return [
        {
            "index": int(i), "baseline": float(baseline[i]),
            "value": float(endpoint[i]), "abs_diff": float(gaps[i]),
        }
        for i in np.argsort(-gaps, kind="stable")[:3] if gaps[i] > 0
    ]


class TimingChecks(CheckSuite):
    """`factory` makes the environment; `steps` per agent; `parallel` environments at once."""

    def __init__(
        self,
        factory: Callable[..., Any],
        *,
        steps: int = 60,
        parallel: int = 0,
        plugin: Any = None,
        require_timescale: bool = False,
        forensics_out: Path | None = None,
        env_id: str | None = None,
    ):
        self.factory = factory
        self.steps = steps
        self.parallel = parallel
        self.plugin = plugin
        self.require_timescale = bool(require_timescale)
        self.forensics_out = Path(forensics_out) if forensics_out is not None else None
        self.env_id = env_id
        self.timing: Timing | None = None
        self.profile: dict[str, Any] | None = None
        self.observe_p99_ms: float | None = None
        self.parity_summary: dict[str, Any] | None = None
        self.capabilities: Any = None
        self.recorded_frames: list[tuple[Any, bytes, str]] | None = None
        self.recorded_noop: Episode | None = None
        self.max_verified_speed: float | None = None
        self.timescale_summary: dict[str, Any] | None = None

    def check_tier(self, spec: CheckSpec) -> CheckTier | None:
        if spec.name == "timescale" and self.require_timescale:
            return CheckTier.REQUIRED
        return spec.tier

    @cached_property
    def runs(self) -> dict[str, Any]:
        """Timing of every step under a do-nothing agent, then a random agent."""

        env = self.factory()
        try:
            raw = env.unwrapped
            self.timing = raw.timing_config
            is_lockstep = getattr(raw.timing_config, "until", None) == "lockstep"
            target_steps = min(self.steps, 10) if is_lockstep else self.steps
            agent_budget_s = 12.0 if is_lockstep else 25.0
            min_steps = 5 if is_lockstep else 15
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
                agent_t0 = time.monotonic()
                while len(steps) < target_steps:
                    if (
                        len(steps) >= min_steps
                        and (time.monotonic() - agent_t0) >= agent_budget_s
                    ):
                        break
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
        minimum = t.min_fps()
        if minimum is not None and fps < (1 - FPS_TOLERANCE) * minimum:
            hint = (
                f"3 x step_hz {t.step_hz:g}; lower step_hz or improve rendering"
                if t.limits.min_fps is None else "explicit limits.min_fps; check render settings"
            )
            raise Fail(f"the game renders {fps:.1f} fps, under min_fps {minimum:g} ({hint})")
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
        t = self.timing or self._timing()
        if not getattr(self.capabilities, "lockstep", False):
            if t.until == "lockstep":
                raise Fail(
                    "until: lockstep requires capabilities.lockstep; implement frozen tick "
                    "stepping and declare it in hello, or select a supported timing mode"
                )
            raise Skip("adapter does not claim lockstep")

        ticks_per_step = t.ticks_per_step
        env = self.factory(timing={"until": "lockstep", "ticks_per_step": ticks_per_step})
        try:
            _, info0 = env.reset(seed=0)
            tick0 = _extract_tick(info0)
            if tick0 is None:
                raise Fail("lockstep bridge must report `tick` in reset/step info")
            sampler = getattr(env, "sample_action", None)
            sample = sampler if callable(sampler) else env.action_space.sample
            _, _, _, _, info1 = env.step(sample())
            tick1 = _extract_tick(info1)
            if tick1 is None or (tick1 - tick0) != ticks_per_step:
                raise Fail(
                    f"lockstep step advanced tick from {tick0} to {tick1} "
                    f"(expected +{ticks_per_step}); honor act.ticks and freeze before replying"
                )
            time.sleep(0.1)
            _, _, _, _, info2 = env.step(sample())
            tick2 = _extract_tick(info2)
            if tick2 is None or (tick2 - tick1) != ticks_per_step:
                raise Fail(
                    f"lockstep after idle: tick {tick1} -> {tick2} (expected +{ticks_per_step}); "
                    "check that the simulation stays frozen between actions"
                )
            return f"+{ticks_per_step} ticks/step, frozen while idle"
        finally:
            env.close()

    @check("timing", tier=CheckTier.CLAIMED)
    def timescale(self) -> str:
        """Verify two-sided 1x <-> Sx parity across an ascending speed ladder and clean reset to 1x."""
        if not getattr(self.capabilities, "timescale", False):
            if self.require_timescale:
                raise Fail("adapter does not claim timescale (--require-timescale)")
            raise Skip("adapter does not claim timescale")
        env = self.factory(timing={"speed": 1.0})
        try:
            seed = 502
            probe_1x = _run_speed_probe(
                env,
                1.0,
                seed=seed,
                max_steps=12,
                max_wall_s=3.5,
                env_id=self.env_id,
                use_teacher=True,
            )
            use_teacher = bool(probe_1x["used_teacher"])
            steps_target = max(probe_1x["steps"], 6)
            expected_1x_period = (
                probe_1x["mean_period_s"]
                if probe_1x["mean_period_s"] is not None
                else (
                    1.0 / max(self.timing.step_hz, 1e-6)
                    if self.timing is not None and getattr(self.timing, "step_hz", 0) > 0
                    else probe_1x["wall_s"] / max(probe_1x["steps"], 1)
                )
            )
            base_sps = max(probe_1x["wall_sps"], 1e-6)
            is_period = self.timing is not None and getattr(self.timing, "until", None) == "period"
            is_lockstep = getattr(self.timing, "until", None) == "lockstep"
            tick_lo, tick_hi = (0.95, 1.05) if is_lockstep else (0.80, 1.25)

            def _check_parity(spd: float, probe: dict[str, Any]) -> tuple[float, dict[str, Any], str | None]:
                entry = _probe_measurements(probe, probe_1x)
                if probe["nan_detected"]:
                    return 0.0, entry, f"speed={spd:g} produced NaN/Inf reward"
                if not probe["frame_coherent"]:
                    return 0.0, entry, f"speed={spd:g} produced incoherent pixel frame shape"

                if is_period and probe["mean_period_s"] is not None:
                    mean_s = float(probe["mean_period_s"])
                    ratio = expected_1x_period / max(mean_s, 1e-6)
                    wall_ok = mean_s <= 0.85 * expected_1x_period
                    wall_err = (
                        f"speed={spd:g} mean step period was {mean_s * 1000:.0f} ms "
                        f"(expected < {0.85 * expected_1x_period * 1000:.0f} ms vs 1x {expected_1x_period * 1000:.0f} ms)"
                    )
                else:
                    ratio = probe["wall_sps"] / base_sps
                    wall_ok = not (probe_1x["steps"] >= 4 and probe["steps"] >= 4 and ratio < 1.15)
                    wall_err = (
                        f"speed={spd:g} showed no real wall-clock speedup "
                        f"({probe['wall_sps']:.2f} steps/s vs 1x {base_sps:.2f} steps/s, ratio={ratio:.2f}x); "
                        "check reset options.speed and profile act, rendering and capture separately"
                    )

                tick_ratio: float | None = None
                sim_dt_ratio: float | None = None
                disp_ratio: float | None = None
                err: str | None = None

                if not wall_ok:
                    err = wall_err

                # Two-sided tick parity (catches both fake speedup and tick overshoot)
                if (
                    err is None
                    and probe_1x["steps"] >= 4
                    and probe["steps"] >= 4
                    and probe_1x["tick_delta"] is not None
                    and probe["tick_delta"] is not None
                    and probe_1x["tick_delta"] >= 2
                ):
                    t1 = probe_1x["tick_delta"] / probe_1x["steps"]
                    t2 = probe["tick_delta"] / probe["steps"]
                    tick_ratio = t2 / max(t1, 1e-6)
                    if tick_ratio < tick_lo or tick_ratio > tick_hi:
                        hint = (
                            "keep act.ticks fixed at every speed and freeze between actions"
                            if is_lockstep else "check decision pacing against game speed"
                        )
                        err = (
                            f"speed={spd:g} simulation tick progress diverged "
                            f"({t2:.2f} vs 1x {t1:.2f} ticks/step, ratio={tick_ratio:.2f}x, "
                            f"expected [{tick_lo:.2f}, {tick_hi:.2f}]); {hint}"
                        )

                # Two-sided sim_t parity (when bridge reports authoritative sim_t)
                if (
                    err is None
                    and probe_1x["steps"] >= 4
                    and probe["steps"] >= 4
                    and probe_1x["sim_t_delta"] is not None
                    and probe["sim_t_delta"] is not None
                    and probe_1x["sim_t_delta"] > 1e-3
                ):
                    s1 = probe_1x["sim_t_delta"] / probe_1x["steps"]
                    s2 = probe["sim_t_delta"] / probe["steps"]
                    sim_dt_ratio = s2 / max(s1, 1e-6)
                    if sim_dt_ratio < 0.80 or sim_dt_ratio > 1.25:
                        err = (
                            f"speed={spd:g} sim_t per step diverged "
                            f"({s2:.4f}s vs 1x {s1:.4f}s, ratio={sim_dt_ratio:.2f}x); "
                            "report simulation seconds, not wall time; keep game time per action fixed"
                        )

                # Two-sided non-clock state displacement parity (catches unscaled movement & physics blow-up)
                if (
                    err is None
                    and probe_1x["steps"] >= 4
                    and probe["steps"] >= 4
                    and probe_1x["state_disp"] is not None
                    and probe["state_disp"] is not None
                    and probe_1x["state_disp"] > 1e-3
                ):
                    d1 = probe_1x["state_disp"] / probe_1x["steps"]
                    d2 = probe["state_disp"] / probe["steps"]
                    disp_ratio = d2 / max(d1, 1e-6)
                    if disp_ratio < 0.60:
                        err = (
                            f"speed={spd:g} simulation progress did not scale "
                            f"(state change/step {d2:.3g} vs 1x {d1:.3g}, ratio={disp_ratio:.2f}x)"
                        )
                    elif disp_ratio > 1.50:
                        err = (
                            f"speed={spd:g} physics/state diverged "
                            f"(state change/step {d2:.3g} vs 1x {d1:.3g}, ratio={disp_ratio:.2f}x)"
                        )
                    if err is not None:
                        entry["endpoint_differences"] = _endpoint_differences(
                            probe_1x["endpoint"], probe["endpoint"]
                        )

                # Capture freshness parity
                if (
                    err is None
                    and probe_1x["has_pixels"]
                    and probe_1x["distinct_frames"] >= 2
                    and probe["steps"] >= 4
                    and probe["distinct_frames"] < max(2, int(0.45 * probe_1x["distinct_frames"]))
                ):
                    err = (
                        f"speed={spd:g} capture freshness degraded "
                        f"({probe['distinct_frames']} distinct frames vs 1x {probe_1x['distinct_frames']})"
                    )

                entry.update({
                    "effective_speedup": round(float(ratio), 2),
                    "tick_ratio": round(tick_ratio, 3) if tick_ratio is not None else None,
                    "sim_dt_ratio": round(sim_dt_ratio, 3) if sim_dt_ratio is not None else None,
                    "disp_ratio": round(disp_ratio, 3) if disp_ratio is not None else None,
                    "wall_speedup": round(probe["wall_sps"] / base_sps, 3),
                })
                return ratio, entry, err

            ladder: list[dict[str, Any]] = []
            # Keep the baseline and failure details even if 2x fails or reset back to 1x fails.
            self.parity_summary = {
                "step_hz": getattr(self.timing, "step_hz", None),
                "ticks_per_step": getattr(self.timing, "ticks_per_step", None) if is_lockstep else None,
                "parity_baseline": _probe_measurements(probe_1x, probe_1x),
                "baseline_sim_per_wall": probe_1x["sim_per_wall"],
                "baseline_sps": round(base_sps, 2),
                "baseline_cost_ms": probe_1x["cost_ms"],
                "parity_max_speed": 1.0,
                "parity_effective_speedup": 1.0,
                "recommended_speed": 1.0,
                "ladder": ladder,
            }
            best_spd = 1.0
            best_eff = 1.0
            best_sps = base_sps

            try:
                if probe_1x["nan_detected"] or not probe_1x["frame_coherent"]:
                    raise Fail("invalid reward or incoherent pixels in 1x baseline")
                for spd in PARITY_SPEED_LADDER:
                    try:
                        probe_s = _run_speed_probe(
                            env,
                            spd,
                            seed=seed,
                            max_steps=steps_target,
                            max_wall_s=3.0,
                            env_id=self.env_id,
                            use_teacher=use_teacher,
                            recorded_actions=None if use_teacher else probe_1x["actions"],
                        )
                    except Exception as exc:
                        ladder.append({
                            "speed": float(spd), "requested_speed": float(spd),
                            "status": "unsupported_speed", "detail": str(exc),
                        })
                        if spd == 2.0:
                            raise Fail(f"speed=2.0 reset/step failed: {exc}") from exc
                        break

                    ratio, entry, err = _check_parity(spd, probe_s)
                    if spd == 2.0:
                        if err is not None:
                            entry["status"] = "failed"
                            entry["detail"] = err
                            ladder.append(entry)
                            raise Fail(err)
                        entry["status"] = "passed"
                        ladder.append(entry)
                        best_spd = 2.0
                        best_eff = ratio
                        best_sps = float(probe_s["wall_sps"])
                    else:
                        if err is not None:
                            entry["status"] = "parity_diverged"
                            entry["detail"] = err
                            ladder.append(entry)
                            break
                        if ratio <= best_eff * 1.10:
                            entry["status"] = "plateau"
                            ladder.append(entry)
                            break
                        entry["status"] = "passed"
                        ladder.append(entry)
                        best_spd = float(spd)
                        best_eff = ratio
                        best_sps = float(probe_s["wall_sps"])
            finally:
                env.reset(seed=seed, options={"speed": 1.0})

            # Prefer the lowest passing rung within 5% of peak measured throughput.
            # A declared period or a very short episode alone cannot justify acceleration.
            candidates = [
                row for row in ladder
                if row["status"] == "passed" and min(row["steps"], probe_1x["steps"]) >= 4
                and row["wall_speedup"] >= 1.15
            ]
            peak = max((row["wall_speedup"] for row in candidates), default=1.0)
            self.parity_summary.update(
                parity_max_speed=best_spd,
                parity_effective_speedup=round(best_eff, 2),
                parity_wall_sps=round(best_sps, 2),
                recommended_speed=next(
                    (row["speed"] for row in candidates if row["wall_speedup"] >= peak * 0.95),
                    1.0,
                ),
            )

            return (
                f"requested speed=2.0 verified, parity up to {best_spd:g}x requested "
                f"({best_sps:.1f} vs 1x {base_sps:.1f} steps/s) and speed=1.0 reset accepted"
            )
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
                        if (
                            (bool(terminated["__all__"]) if isinstance(terminated, dict) else bool(terminated))
                            or (bool(truncated["__all__"]) if isinstance(truncated, dict) else bool(truncated))
                        ):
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
