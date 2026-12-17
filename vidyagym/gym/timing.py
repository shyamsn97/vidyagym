"""How an environment keeps time: the decision rate, what the observation carries, and the limits
a run must stay within to be comparable. See docs/REAL_TIME_STEPPING.md.

A `Timing` comes from four places, each overriding the one before it: the defaults here, the
package's `vidyagym.yaml` `timing:` section, the host file `~/.vidyagym/timing.yaml`, and
`make(..., timing=...)`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Until = Literal["period", "ready", "lockstep"]
Benchmark = Literal["off", "summary", "trace"]
OnViolation = Literal["flag", "warn", "raise"]

HOST_FILE = "timing.yaml"

PROFILES: dict[str, dict[str, Any]] = {
    "slow-host": {"step_hz": 5, "limits": {"max_late_fraction": 0.05}},
    "fast": {"step_hz": 20},
}
"""Built-in profiles; the host file's `profiles:` adds to and overrides these."""


class TimingError(ValueError):
    pass


@dataclass(frozen=True)
class Limits:
    """What a run must stay within. A per-step limit is broken when more than
    `max_late_fraction` of the episode's last `window` steps exceed it; `min_fps` is checked
    on the window's mean frame rate. `None` means the default noted on each field."""

    window: int = 200
    max_late_fraction: float = 0.01
    max_inference_ms: float | None = None
    """Default: one period (with `until: period`; unchecked with `until: ready`)."""
    min_fps: float | None = None
    """Default: 3 x step_hz for free-running games only. Explicit limits apply in any mode."""
    max_frame_age_ms: float | None = None
    """Default: one period (frame ages come from the window capture)."""
    max_latency_ms: float | None = None
    """Action-to-effect time from the latency probe; unchecked by default."""

    def __post_init__(self) -> None:
        if self.window < 1:
            raise TimingError("limits.window must be at least 1")
        if not 0 <= self.max_late_fraction <= 1:
            raise TimingError("limits.max_late_fraction must be in [0, 1]")
        for name in ("max_inference_ms", "min_fps", "max_frame_age_ms", "max_latency_ms"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise TimingError(f"limits.{name} must be positive")


@dataclass(frozen=True)
class Timing:
    """The decision clock and what each step measures (rtgym's names in parentheses)."""

    step_hz: float = 10.0
    """Decisions per second at 1x game speed (1 / time_step_duration)."""
    speed: float = 1.0
    """Configurable game-speed multiplier (> 0; 1.0 = faithful real-time/natural speed).
    Requires `capabilities.timescale = True` when != 1.0. For `until: period`, scales the
    decision rate (`effective_step_hz = step_hz * speed`) so decisions per game-second stay
    constant while wall-clock episodes run `speed`x faster."""
    capture_at: float = 1.0
    """Fraction of the period at which the observation is read (start_obs_capture / period)."""
    max_overrun: float = 1.0
    """A period may stretch to (1 + max_overrun) x period before the schedule restarts
    (time_step_timeout_factor)."""
    until: Until = "period"
    """'period': real time, one decision per period, the action applied at the next period
    boundary. 'ready': turn-based, a step returns once the game accepts input again.
    'lockstep': the bridge freezes the game between steps and advances `ticks_per_step` ticks
    per `step()`."""
    ticks_per_step: int = 1
    """Game ticks advanced per `step()` when `until: lockstep`."""
    action_buffer: int = 1
    """The last N actions sent, in obs['actions'] (act_buf_len); 0 leaves them out."""
    reset_action_buffer: bool = True
    """Refill the action buffer with no-ops on reset (reset_act_buf)."""
    frame_stack: int = 1
    """The last N frames in obs['pixels'], oldest first; 1 keeps pixels (H, W, 3)."""
    wait_on_done: bool = True
    """Release inputs and stop the clock when an episode ends (wait_on_done)."""
    fps_cap: float | None = None
    """Cap the game's frame rate at launch; an error where no mechanism applies."""
    latency_ms: float | None = None
    """Deliver observations exactly this old (frame age plus capture-to-delivery time)."""
    benchmark: Benchmark = "summary"
    smoothing: float = 0.2
    """Polyak factor of the 'summary' averages (benchmark_polyak)."""
    limits: Limits = field(default_factory=Limits)
    on_violation: OnViolation = "flag"

    def __post_init__(self) -> None:
        if not self.step_hz > 0:
            raise TimingError("step_hz must be positive")
        if not self.speed > 0:
            raise TimingError("speed must be positive")
        if not 0 < self.capture_at <= 1:
            raise TimingError("capture_at must be in (0, 1]")
        if self.max_overrun < 0:
            raise TimingError("max_overrun must be >= 0")
        if self.until not in ("period", "ready", "lockstep"):
            raise TimingError("until must be 'period', 'ready', or 'lockstep'")
        if self.ticks_per_step < 1:
            raise TimingError("ticks_per_step must be at least 1")
        if self.action_buffer < 0:
            raise TimingError("action_buffer must be >= 0")
        if self.frame_stack < 1:
            raise TimingError("frame_stack must be >= 1")
        if self.fps_cap is not None and self.fps_cap <= 0:
            raise TimingError("fps_cap must be positive")
        if self.latency_ms is not None:
            if self.latency_ms <= 0:
                raise TimingError("latency_ms must be positive")
            if self.until != "period":
                raise TimingError("latency_ms applies to until: period only")
        if self.benchmark not in ("off", "summary", "trace"):
            raise TimingError("benchmark must be 'off', 'summary' or 'trace'")
        if not 0 < self.smoothing <= 1:
            raise TimingError("smoothing must be in (0, 1]")
        if self.on_violation not in ("flag", "warn", "raise"):
            raise TimingError("on_violation must be 'flag', 'warn' or 'raise'")

    @property
    def effective_step_hz(self) -> float:
        return self.step_hz * self.speed if self.until == "period" else self.step_hz

    @property
    def period(self) -> float:
        return 1.0 / self.effective_step_hz

    def max_inference(self) -> float | None:
        if self.limits.max_inference_ms is not None:
            return self.limits.max_inference_ms / 1000
        return self.period if self.until == "period" else None

    def min_fps(self) -> float | None:
        if self.limits.min_fps is not None:
            return self.limits.min_fps
        return 3 * self.step_hz if self.until == "period" else None

    def max_frame_age(self) -> float:
        if self.limits.max_frame_age_ms is not None:
            return self.limits.max_frame_age_ms / 1000
        return self.period

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, changes: dict[str, Any]) -> Timing:
        """This timing with `changes` (Timing fields; `limits` may be a partial dict)."""

        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise TimingError(f"unknown timing field(s): {', '.join(sorted(unknown))}")
        changes = dict(changes)
        if "limits" in changes:
            limits = changes["limits"]
            if isinstance(limits, dict):
                bad = set(limits) - {f.name for f in dataclasses.fields(Limits)}
                if bad:
                    raise TimingError(f"unknown limits field(s): {', '.join(sorted(bad))}")
                changes["limits"] = dataclasses.replace(self.limits, **limits)
            elif not isinstance(limits, Limits):
                raise TimingError("limits must be a mapping or a Limits")
        try:
            return dataclasses.replace(self, **changes)
        except TypeError as exc:
            raise TimingError(str(exc)) from None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Timing:
        return cls().replace(data)


@dataclass(frozen=True)
class ResolvedTiming:
    timing: Timing
    sources: tuple[str, ...]
    """Where the timing came from, in order: defaults, manifest, host:<game>, profile:<name>,
    make."""


def host_file() -> Path:
    from vidyagym.paths import home

    return home() / HOST_FILE


def load_host_file(path: Path | None = None) -> dict[str, Any]:
    """`~/.vidyagym/timing.yaml`: `profiles: {name: {...}}` and `games: {id: {...}}`."""

    path = path or host_file()
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or set(data) - {"profiles", "games"}:
        raise TimingError(f"{path}: expected a mapping with 'profiles' and/or 'games'")
    return data


def profile(name: str, host: dict[str, Any] | None = None) -> dict[str, Any]:
    host = load_host_file() if host is None else host
    profiles = {**PROFILES, **(host.get("profiles") or {})}
    if name not in profiles:
        raise TimingError(
            f"no timing profile {name!r}; known: {', '.join(sorted(profiles))} "
            f"(add profiles to {host_file()})"
        )
    return dict(profiles[name])


def resolve_timing(
    game: str,
    declared: dict[str, Any] | None = None,
    requested: Timing | dict[str, Any] | str | None = None,
    *,
    host: dict[str, Any] | None = None,
) -> ResolvedTiming:
    """Defaults, then the package's `declared` timing, then this host's entry for `game`, then
    `requested` (a `Timing` replaces everything, a dict overrides fields, a str is a profile)."""

    host = load_host_file() if host is None else host
    timing, sources = Timing(), ["defaults"]
    if declared:
        timing, sources = timing.replace(declared), [*sources, "manifest"]
    games = host.get("games") or {}
    if game in games:
        timing, sources = timing.replace(games[game]), [*sources, f"host:{game}"]
    if isinstance(requested, Timing):
        timing, sources = requested, ["make"]
    elif isinstance(requested, str):
        timing = timing.replace(profile(requested, host))
        sources.append(f"profile:{requested}")
    elif requested:
        timing, sources = timing.replace(requested), [*sources, "make"]
    return ResolvedTiming(timing, tuple(sources))


def write_profile(name: str, values: dict[str, Any], path: Path | None = None) -> Path:
    """Add or replace a named profile in the host file."""

    return _write_host_entry("profiles", name, values, path)


def write_game_timing(game: str, values: dict[str, Any], path: Path | None = None) -> Path:
    """Set this host's timing for `game` (merged over its existing entry)."""

    path = path or host_file()
    current = (load_host_file(path).get("games") or {}).get(game) or {}
    return _write_host_entry("games", game, {**current, **values}, path)


def _write_host_entry(
    section: str, name: str, values: dict[str, Any], path: Path | None
) -> Path:
    path = path or host_file()
    data = load_host_file(path)
    Timing().replace(values)
    data.setdefault(section, {})[name] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
