"""`vidyagym timing calibrate`: measure what this machine and game can sustain, and suggest a
`step_hz` that keeps the timing limits.

Nothing about the game is controlled: the game runs live while `observe` is polled to measure the
bridge's cost and the game's frame rate, and the plugin's `probe_action` measures input latency.
"""

from __future__ import annotations

import hashlib
import statistics
import time
from typing import Any

import numpy as np

from vidyagym.runtime.clock import now
from vidyagym.runtime.probe import probe_latency
from vidyagym.runtime.timing import Timing

OVERHEAD_SHARE = 0.25
"""`act` plus `observe` may use at most this share of a period."""
HZ_CHOICES = (60, 50, 40, 30, 20, 15, 10, 8, 5, 4, 2, 1)


def _p95(values: list[float]) -> float:
    return float(np.percentile(values, 95)) if values else 0.0


def measure(adapter: Any, seconds: float = 3.0) -> dict[str, Any]:
    """Poll `observe` for `seconds` and time `act` with the do-nothing action."""

    observe_s, act_s, intervals, ages = [], [], [], []
    digests: list[bytes] = []
    counted: list[tuple[float, int]] = []
    noop = getattr(adapter, "noop_action", None)
    end = now() + seconds
    while now() < end:
        began = now()
        observed = adapter.observe()
        observe_s.append(now() - began)
        pixels = observed.observation["pixels"]
        digest = hashlib.sha1(pixels.tobytes()).digest()
        if not digests or digest != digests[-1]:
            digests.append(digest)
        if observed.frame_interval:
            intervals.append(observed.frame_interval)
        if observed.frame_age is not None:
            ages.append(observed.frame_age)
        if observed.frames is not None:
            counted.append((observed.t, observed.frames))
        if noop is not None and len(act_s) < 50:
            began = now()
            adapter.act(noop)
            act_s.append(now() - began)
        time.sleep(0.001)
    fps, source = None, None
    if len(counted) >= 2 and counted[-1][0] > counted[0][0]:
        fps = (counted[-1][1] - counted[0][1]) / (counted[-1][0] - counted[0][0])
        source = "frame counter"
    elif intervals:
        fps, source = 1 / statistics.median(intervals), "frame_interval_ms"
    elif len(digests) > 1:
        fps, source = (len(digests) - 1) / seconds, "frame changes (a lower bound)"
    return {
        "seconds": seconds,
        "observes": len(observe_s),
        "get_obs_p95_ms": _p95(observe_s) * 1000,
        "send_control_p95_ms": _p95(act_s) * 1000,
        "frame_age_p95_ms": _p95(ages) * 1000 if ages else None,
        "fps": fps,
        "fps_source": source,
    }


def suggest(measured: dict[str, Any], timing: Timing) -> dict[str, Any]:
    """The fastest `step_hz` (from `HZ_CHOICES`, capped at the declared one) whose period fits
    the bridge's overhead and is at most a third of the frame rate; and whether the declared
    timing fits."""

    overhead = (measured["get_obs_p95_ms"] + measured["send_control_p95_ms"]) / 1000
    limits = []
    if overhead > 0:
        limits.append(OVERHEAD_SHARE / overhead)
    fps = measured["fps"]
    if fps:
        min_fps_ratio = timing.min_fps() / timing.step_hz
        limits.append(fps / min_fps_ratio)
    ceiling = min(limits) if limits else timing.step_hz
    fits = timing.step_hz <= ceiling
    choices = [hz for hz in HZ_CHOICES if hz <= min(ceiling, timing.step_hz)]
    suggested = timing.step_hz if fits else (choices[0] if choices else None)
    reasons = []
    if overhead > 0 and timing.step_hz > OVERHEAD_SHARE / overhead:
        reasons.append(
            f"act + observe take {overhead * 1000:.1f} ms (p95), more than "
            f"{OVERHEAD_SHARE:.0%} of a {timing.period * 1000:.0f} ms period"
        )
    if fps and timing.min_fps() > fps:
        reasons.append(
            f"the game renders {fps:.0f} fps, below min_fps {timing.min_fps():g} for "
            f"step_hz {timing.step_hz:g}"
        )
    return {
        "declared_step_hz": timing.step_hz,
        "fits": fits,
        "max_step_hz": ceiling,
        "suggested_step_hz": suggested,
        "reasons": reasons,
    }


def calibrate(env: Any, seconds: float = 3.0, seed: int = 0) -> dict[str, Any]:
    """Reset `env` (a `VidyaEnv`), stop its clock, and measure; the game keeps running."""

    raw = env.unwrapped
    raw.reset(seed=seed)
    raw.wait()
    measured = measure(raw.adapter, seconds)
    latency = probe_latency(raw.adapter)
    measured["latency_ms"] = None if latency is None else latency * 1000
    return {
        "timing": raw.timing_config.to_dict(),
        "sources": list(raw.timing_sources),
        "measured": measured,
        "suggestion": suggest(measured, raw.timing_config),
    }
