"""Trace-format primitives with no package or game-runtime dependencies."""

from __future__ import annotations

import functools
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.codec import to_wire
from vidyagym.gym.env import ENV_INFO
from vidyagym.gym.frames import frame_digest

ERROR_REASONS = ("adapter_error", "step_timeout")


def strip_pixels(observation: Any) -> Any:
    if isinstance(observation, dict) and "pixels" in observation:
        return {key: value for key, value in observation.items() if key != "pixels"}
    return observation


def frame_hash(observation: Any) -> str | None:
    pixels = observation.get("pixels") if isinstance(observation, dict) else None
    if not isinstance(pixels, np.ndarray):
        return None
    return str(frame_digest(pixels, length=16))


def _cpu() -> str:
    if platform.system() == "Darwin":
        found = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


@functools.cache
def host_summary() -> dict[str, Any]:
    try:
        release = version("vidyagym")
    except PackageNotFoundError:
        release = "unknown"
    return {
        "os": {"Darwin": "macos", "Windows": "windows"}.get(
            platform.system(), "linux"
        ),
        "arch": platform.machine(),
        "cpu": _cpu(),
        "python": platform.python_version(),
        "vidyagym": release,
    }


def header(
    env: gym.Env,
    environment: str | None = None,
    *,
    seed: int | None = None,
    task_kwargs: dict[str, Any] | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    raw = env.unwrapped
    adapter = getattr(raw, "adapter", None)
    spec = getattr(adapter, "spec", None)
    noop = getattr(env, "noop_action", getattr(raw, "noop_action", None))
    action_map = getattr(env, "action_map", None)
    return {
        "type": "header",
        "environment": environment,
        "seed": seed,
        "code": code,
        "timing": raw.timing_config.to_dict(),
        "timing_sources": list(getattr(raw, "timing_sources", ())),
        "capabilities": raw.capabilities.model_dump(mode="json"),
        "step_timeout_s": getattr(spec, "step_timeout_s", None),
        "max_steps": getattr(raw.task, "max_steps", None),
        "noop_action": None if noop is None else to_wire(noop),
        "actions": action_map.describe() if action_map is not None else None,
        "host": dict(host_summary()),
        "task_kwargs": to_wire(task_kwargs or {}),
    }


def frames_path(trace: str | Path) -> Path:
    trace = Path(trace)
    return trace.with_name(trace.stem + ".frames.npz")


__all__ = [
    "ENV_INFO",
    "ERROR_REASONS",
    "frame_hash",
    "frames_path",
    "header",
    "host_summary",
    "strip_pixels",
]
