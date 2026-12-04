"""Executable adapter qualification; reports are produced by tests, never by an agent."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import (
    check_action_space,
    check_observation_space,
    check_reset_options,
    check_reset_return_type,
    check_space_limit,
)
from gymnasium.utils.passive_env_checker import (
    env_reset_passive_checker,
    env_step_passive_checker,
)

from vidyagym._version import __version__
from vidyagym.checks import Checklist, CheckSuite, Skip, check, visible_state
from vidyagym.gym import api
from vidyagym.gym.api import make
from vidyagym.gym.codec import to_wire
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.qualification.timing import TimingChecks
from vidyagym.gym.qualification.validity import TaskValidity, ValidityConfig
from vidyagym.gym.rollout import Rollout
from vidyagym.schemas import (
    CORE_PROTOCOL_VERSION,
    CapabilitySet,
    CheckResult,
    CheckStatus,
    CheckTier,
    QualificationIdentity,
    QualificationReport,
)

log = logging.getLogger("vidyagym.qualify")


def _sample_action(env: Any) -> Any:
    sampler = getattr(env, "sample_action", None)
    return sampler() if callable(sampler) else env.action_space.sample()


def _alt_action_value(space: gym.Space, noop_val: Any) -> Any:
    """Pick a valid value in `space` furthest from `noop_val`."""

    if isinstance(space, gym.spaces.Discrete):
        cur = int(noop_val)
        lo, hi = int(space.start), int(space.start) + int(space.n) - 1
        return hi if abs(hi - cur) >= abs(lo - cur) else lo
    if isinstance(space, gym.spaces.Box):
        cur = np.asarray(noop_val, dtype=space.dtype)
        lo = np.where(np.isfinite(space.low), space.low, cur - 1.0)
        hi = np.where(np.isfinite(space.high), space.high, cur + 1.0)
        pick = np.where(np.abs(hi - cur) >= np.abs(lo - cur), hi, lo)
        return np.asarray(pick, dtype=space.dtype).reshape(space.shape)
    if isinstance(space, gym.spaces.MultiBinary):
        return (1 - np.asarray(noop_val, dtype=space.dtype)).astype(space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete):
        return ((np.asarray(noop_val, dtype=space.dtype) + 1) % space.nvec).astype(space.dtype)
    return space.sample()


def _obs_state(obs: Any) -> Any:
    return visible_state(_tree(obs.get("state"))) if isinstance(obs, dict) else visible_state(_tree(obs))


def _obs_pixels(obs: Any) -> np.ndarray | None:
    if isinstance(obs, dict) and isinstance(obs.get("pixels"), np.ndarray):
        return obs["pixels"]
    return None


def _pixel_drift(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def _step_window(
    env: Any, initial_obs: Any, action: Any, *, steps: int = 3
) -> tuple[Any, set[str], np.ndarray | None, float]:
    state = _obs_state(initial_obs)
    first_frame = _obs_pixels(initial_obs)
    last_frame = first_frame
    events: set[str] = set()
    max_drift = 0.0
    for _ in range(steps):
        obs, _, terminated, truncated, info = env.step(action)
        state = _obs_state(obs)
        frame = _obs_pixels(obs)
        if frame is not None:
            max_drift = max(max_drift, _pixel_drift(first_frame, frame))
            last_frame = frame
        for ev in info.get("events") or ():
            kind = ev.get("kind") if isinstance(ev, dict) else getattr(ev, "kind", None)
            if kind:
                events.add(str(kind))
        if terminated or truncated:
            break
    return state, events, last_frame, max_drift


def _step_window_trace(
    env: Any, initial_obs: Any, action: Any, *, steps: int = 3
) -> tuple[list[tuple[Any, set[str], np.ndarray | None]], float]:
    """Record per-step `(state, cumulative_events, frame)` snapshots for early-exit comparison."""
    first_frame = _obs_pixels(initial_obs)
    events: set[str] = set()
    max_drift = 0.0
    trace: list[tuple[Any, set[str], np.ndarray | None]] = []
    for _ in range(steps):
        obs, _, terminated, truncated, info = env.step(action)
        state = _obs_state(obs)
        frame = _obs_pixels(obs)
        if frame is not None:
            max_drift = max(max_drift, _pixel_drift(first_frame, frame))
        for ev in info.get("events") or ():
            kind = ev.get("kind") if isinstance(ev, dict) else getattr(ev, "kind", None)
            if kind:
                events.add(str(kind))
        trace.append((state, set(events), frame))
        if terminated or truncated:
            break
    return trace, max_drift


def _control_changed_from_reset(
    env: Any,
    alt_action: Any,
    *,
    noop_trace: list[tuple[Any, set[str], np.ndarray | None]],
    noop_drift: float,
) -> bool:
    """Step `alt_action` up to `len(noop_trace)` steps, exiting early as soon as response shows."""
    obs0, _ = env.reset(seed=7)
    events: set[str] = set()
    steps = max(len(noop_trace), 1)
    for idx in range(steps):
        obs, _, terminated, truncated, info = env.step(alt_action)
        alt_state = _obs_state(obs)
        alt_frame = _obs_pixels(obs)
        for ev in info.get("events") or ():
            kind = ev.get("kind") if isinstance(ev, dict) else getattr(ev, "kind", None)
            if kind:
                events.add(str(kind))
        ref_state, ref_events, ref_frame = noop_trace[min(idx, len(noop_trace) - 1)]
        if alt_state != ref_state:
            return True
        if events - ref_events:
            return True
        if _pixel_drift(alt_frame, ref_frame) > max(1.0, 2.0 * noop_drift):
            return True
        if terminated or truncated:
            break
    return False


def _control_changed_after_warmup(
    env: Any, noop: Any, alt_action: Any, *, noop_drift: float
) -> bool:
    """Second chance for precondition-gated controls (e.g. `reload` after firing a shot).

    Replays the same short random warmup twice (once followed by `noop`, once by `alt_action`)
    after a `noop` flush step so real-time `until: period` one-step action lag cannot masquerade
    as a control effect.
    """
    env.action_space.seed(7)
    warmup = [_sample_action(env) for _ in range(3)]

    def run_tail(tail_action: Any):
        obs, _ = env.reset(seed=7)
        for act in (*warmup, noop):
            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                return None
        return _step_window(env, obs, tail_action, steps=3)

    base = run_tail(noop)
    if base is None:
        return False
    probe = run_tail(alt_action)
    if probe is None:
        return False
    base_state, base_events, base_frame, base_drift = base
    alt_state, alt_events, alt_frame, _ = probe
    if alt_state != base_state:
        return True
    if alt_events - base_events:
        return True
    return _pixel_drift(alt_frame, base_frame) > max(1.0, 2.0 * max(noop_drift, base_drift))


def check_env_structure(env: Any) -> None:
    """Gymnasium's `check_env` without its same-seed determinism assertions (real-time info
    has timing that differs between runs; `deterministic_trace` checks the rest): spaces,
    reset/step return types, and reset options."""

    check_action_space(env.action_space)
    check_space_limit(env.action_space, "action")
    check_observation_space(env.observation_space)
    check_space_limit(env.observation_space, "observation")
    check_reset_return_type(env)
    check_reset_options(env)
    env_reset_passive_checker(env)
    env_step_passive_checker(env, _sample_action(env))


def _game_untouched(report: dict[str, Any] | None) -> CheckResult:
    """The run left the game's install and settings as they were (see launch/guard.py)."""

    if report is None:
        return CheckResult(
            name="game_untouched",
            status=CheckStatus.SKIPPED,
            tier=CheckTier.REQUIRED,
            detail="no protected game directories",
        )
    left = report.get("unrestorable", [])
    if left:
        return CheckResult(
            name="game_untouched",
            status=CheckStatus.FAILED,
            tier=CheckTier.REQUIRED,
            detail=(
                f"the game changed {len(left)} protected file(s) VidyaGym could not undo: "
                + ", ".join(left[:5])
                + "; don't write into the game install or its settings, or list "
                "runtime-only paths in game_writes"
            ),
        )
    undone = len(report.get("restored", [])) + len(report.get("removed", []))
    return CheckResult(
        name="game_untouched",
        status=CheckStatus.PASSED,
        tier=CheckTier.REQUIRED,
        detail=f"{undone} runtime change(s) undone" if undone else None,
    )


def _arrays(value: Any, prefix: str = "") -> list[tuple[str, np.ndarray]]:
    if isinstance(value, np.ndarray):
        return [(prefix or "obs", value)]
    if isinstance(value, dict):
        out: list[tuple[str, np.ndarray]] = []
        for k, v in value.items():
            out.extend(_arrays(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for i, v in enumerate(value):
            out.extend(_arrays(v, f"{prefix}[{i}]"))
        return out
    return []


def _check_distinct_buffers(prev_obs: Any, obs: Any, prev_info: Any, info: Any) -> None:
    """Verify reset/step return distinct observation and info objects (Gymnasium 1.4 check)."""

    if obs is prev_obs and isinstance(obs, (dict, list, np.ndarray)):
        raise AssertionError(
            "step() reused the previous observation object; return a fresh copy each step"
        )
    if info is prev_info:
        raise AssertionError(
            "step() reused the previous info dict; return a fresh dict each step"
        )
    prev_arrays = dict(_arrays(prev_obs))
    for path, arr in _arrays(obs):
        earlier = prev_arrays.get(path)
        if earlier is not None and arr.size > 0 and np.shares_memory(earlier, arr):
            raise AssertionError(
                f"step() reused the same mutable numpy buffer for {path!r} across timesteps"
            )


def _same(a: Any, b: Any) -> bool:
    """JSON values equal up to float rounding (a bridge may echo 2 as 2.0)."""

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers):
        return (
            not isinstance(a, bool) and not isinstance(b, bool) and math.isclose(a, b)
        )
    return a == b


CLOCK_FIELDS = {"epoch", "t", "timing", "timing_config", "timing_sources"}
"""Info that differs between identical runs: reset counts on a reused game, host times, and
timing measurements."""


def _no_clock(tree: Any) -> Any:
    """`tree` (an info dict) without `CLOCK_FIELDS`, which are not game state."""

    if isinstance(tree, dict):
        return {k: _no_clock(v) for k, v in tree.items() if k not in CLOCK_FIELDS}
    if isinstance(tree, list):
        return [_no_clock(item) for item in tree]
    return tree


def _tree(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tolist())
    if isinstance(value, dict):
        return {key: _tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_tree(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _current_runs(
    directory: Path, environment: str, options: dict[str, Any]
) -> list[dict[str, Any]]:
    """Select recordings in `directory` for `environment` via `RunStore` (current-code first)."""

    from vidyagym.gym.evidence import RunStore
    from vidyagym.gym.session import code_version

    current_code = code_version(environment)
    selection = RunStore(directory).select_for_qualification(
        environment,
        current_code=current_code,
        options=options,
    )
    return selection.active_records()


class Qualification(CheckSuite):
    """Staged checks: protocol, API, observations, timing, then task validity.

    Checks are classified as REQUIRED (must pass), CLAIMED (run only when the adapter claims the
    capability), or ADVISORY (reported as WARN, never blocks). Pass `only=[...]` to run a subset
    of checks while iterating.
    """

    report_kind = QualificationReport
    log = log
    fail_fast_stages = frozenset({"protocol", "api"})

    def __init__(
        self,
        adapter_id: str,
        *,
        task: str | None = None,
        options: dict[str, Any] | None = None,
        steps: int = 10,
        frame_steps: int = 60,
        validity: ValidityConfig | bool | None = None,
        runs: Sequence[dict[str, Any]] | Path = (),
        timing_steps: int = 60,
        parallel: int = 0,
        identity: QualificationIdentity | None = None,
        only: Sequence[str] | None = None,
    ):
        self._target = adapter_id
        self.adapter_id, self.task, self.plugin = api.resolve_target(adapter_id, task)
        self.options = options or {}
        self.steps, self.frame_steps = steps, frame_steps
        self.validity = validity
        if isinstance(runs, Path):
            runs = _current_runs(runs, f"{self.adapter_id}/{self.task}", self.options)
        self.runs = runs
        self.capabilities = CapabilitySet()
        self.identity = identity or QualificationIdentity(
            vidyagym_version=__version__,
            protocol_version=CORE_PROTOCOL_VERSION,
        )
        self.only = set(only) if only else None
        self._explicit_attach = self.options.get("attach") is True
        self._is_bridge_backed = getattr(self.plugin, "manifest", None) is not None
        # The first check cold-launches the game (unless attach=True was explicitly requested);
        # later checks reuse it instead of relaunching a slow game for every check.
        self.game: Any = None
        self.timing_checks = TimingChecks(
            self.factory,
            steps=timing_steps,
            parallel=parallel,
            plugin=self.plugin,
        )
        config = self.validity if isinstance(self.validity, ValidityConfig) else None
        self.validity_suite = (
            None
            if self.validity is False
            else TaskValidity(
                self.factory,
                config,
                self.runs,
                precomputed_noop=lambda: self.timing_checks.recorded_noop,
            )
        )

    def factory(
        self,
        timing: dict[str, Any] | None = None,
        instance: int | None = None,
        *,
        cold_launch: bool = False,
    ) -> VidyaEnv:
        """The environment under test; `timing` overrides fields of the requested timing,
        `instance` selects the plugin's `instance_options(instance)`."""

        options = dict(self.options)
        if cold_launch and self._is_bridge_backed and not self._explicit_attach:
            options["attach"] = False
        if timing:
            requested = options.get("timing")
            if isinstance(requested, str):
                from vidyagym.gym.timing import profile

                requested = profile(requested)
            options["timing"] = {**(requested or {}), **timing}
        if instance is not None:
            extra = getattr(self.plugin, "instance_options", None)
            if callable(extra):
                options.update(extra(instance))
        return make(self._target, task=self.task, record=False, **options)

    def extra_checks(self) -> list[tuple[str, str, Callable[[], Any]]]:
        """The plugin's own reference checks (`qualification_checks`), in the api stage."""

        extra = getattr(self.plugin, "qualification_checks", None)
        if not callable(extra):
            return []
        return [("api", name, run) for name, run in extra(self.options)]

    def followed_by(self) -> list[CheckSuite]:
        if self.validity_suite is None:
            return [self.timing_checks]
        return [self.timing_checks, self.validity_suite]

    def setup(self) -> None:
        if self.only is not None:
            known = self.all_check_names() | {"game_untouched"}
            unknown = sorted(self.only - known)
            if unknown:
                raise ValueError(
                    f"unknown check(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}"
                )
            if "reset" not in self.only:
                env = self.factory(cold_launch=True)
                try:
                    env.reset(seed=0)
                    self.capabilities = env.unwrapped.capabilities
                    detach = getattr(env.unwrapped.adapter, "detach", None)
                    if callable(detach) and not self._explicit_attach:
                        self.game = detach()
                finally:
                    env.close()

    def run(self, *, only: set[str] | None = None) -> QualificationReport:
        selected = only if only is not None else self.only
        return super().run(only=selected)  # type: ignore[return-value]

    def teardown(self, checklist: Checklist) -> None:
        want_guard = checklist.only is None or "game_untouched" in checklist.only
        if self.game is not None:
            stop_result = self.game.stop()
            if not want_guard:
                return
            if isinstance(stop_result, dict) and stop_result.get("alive"):
                checklist.add(
                    CheckResult(
                        name="game_untouched",
                        status=CheckStatus.FAILED,
                        tier=CheckTier.REQUIRED,
                        detail=(
                            "game process could not be stopped "
                            f"({stop_result.get('terminal_state')}); guard restore deferred"
                        ),
                    )
                )
            else:
                checklist.add(_game_untouched(getattr(self.game, "guard_report", None)))
        elif (
            want_guard
            and self._is_bridge_backed
            and not self._explicit_attach
            and any(
                c.name == "reset" and c.status == CheckStatus.PASSED
                for c in checklist.checks
            )
        ):
            checklist.add(
                CheckResult(
                    name="game_untouched",
                    status=CheckStatus.FAILED,
                    tier=CheckTier.REQUIRED,
                    detail=(
                        "qualification did not cold-launch the game (attached to an existing "
                        "process); stop running instances before qualifying or pass "
                        "-o attach=true for interactive debugging only"
                    ),
                )
            )

    def _measurements(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.validity_suite is not None:
            out.update(self.validity_suite.measurements())
        if self.timing_checks.observe_p99_ms is not None:
            out["observe_p99_ms"] = round(self.timing_checks.observe_p99_ms, 1)
        out["seeded_resets"] = bool(
            self.capabilities.seeded_reset or self.capabilities.deterministic
        )
        return out

    def report_fields(self) -> dict[str, Any]:
        return {
            "qualification_schema_version": 2,
            "adapter_id": self.adapter_id,
            "task": self.task,
            "vidyagym_version": __version__,
            "identity": self.identity,
            "capabilities": self.capabilities,
            "timing_profile": self.timing_checks.profile,
            "measurements": self._measurements(),
        }

    @check("protocol", name="reset", tier=CheckTier.REQUIRED)
    def reset_and_observe(self) -> None:
        env = self.factory(cold_launch=True)
        try:
            observation, info = env.reset(seed=0)
            self.capabilities = env.unwrapped.capabilities
            detach = getattr(env.unwrapped.adapter, "detach", None)
            if callable(detach) and not self._explicit_attach:
                self.game = detach()
            matches = getattr(env.unwrapped.task, "start_matches", None)
            def _verify_reset(obs: Any, inf: Any, idx: int) -> None:
                if obs not in env.observation_space:
                    raise AssertionError(f"reset #{idx} observation is outside observation_space")
                if not isinstance(inf, dict):
                    raise AssertionError(f"reset #{idx} info must be a dict")
                r_info = inf.get("reset")
                if isinstance(r_info, dict) and r_info.get("terminated") is True:
                    raise AssertionError(f"reset #{idx} returned an already-terminated state")
                if callable(matches):
                    st = obs.get("state") if isinstance(obs, dict) else obs
                    verdict = matches(st)
                    if verdict is not True and verdict not in (None, ""):
                        problem = verdict if isinstance(verdict, str) else "does not match start_matches"
                        raise AssertionError(f"reset #{idx} state failed start_matches: {problem}")

            _verify_reset(observation, info, 0)
            # Stress-test repeated mid-episode resets across seeds to catch async spawn/cleanup
            # races (e.g. entity count overshoots, mid-air spawns, or stale state between episodes).
            for idx in range(1, 5):
                for _ in range(3):
                    _, _, term, trunc, _ = env.step(_sample_action(env))
                    if term or trunc:
                        break
                obs_i, info_i = env.reset(seed=idx)
                _verify_reset(obs_i, info_i, idx)
        finally:
            env.close()

    @check("api", tier=CheckTier.REQUIRED)
    def gymnasium_api(self) -> None:
        env = self.factory()
        try:
            check_env_structure(env)
            prev_obs, prev_info = env.reset(seed=0)
            for _ in range(3):
                result = env.step(_sample_action(env))
                if len(result) != 5:
                    raise AssertionError("step() must return a five-tuple")
                observation, reward, terminated, truncated, info = result
                if observation not in env.observation_space:
                    raise AssertionError(
                        "step observation is outside observation_space"
                    )
                if not isinstance(reward, float):
                    raise AssertionError(f"reward must be float, got {type(reward)}")
                if not isinstance(info, dict):
                    raise AssertionError("step info must be a dict")
                _check_distinct_buffers(prev_obs, observation, prev_info, info)
                prev_obs, prev_info = observation, info
                if terminated or truncated:
                    break
        finally:
            env.close()

    @check("api", tier=CheckTier.CLAIMED)
    def reset_fingerprint(self) -> None:
        if not (self.capabilities.seeded_reset or self.capabilities.deterministic):
            raise Skip("adapter does not claim seeded_reset")
        env = self.factory()
        try:
            rollout = Rollout(env)
            first = rollout.run(seed=11, cap=3).fingerprint
            if first is None:
                raise AssertionError("reset() must return a state fingerprint")
            second = rollout.reset(11).fingerprint
            if first != second:
                raise AssertionError(
                    f"same-seed resets produced different fingerprints: {first} != {second}"
                )
        finally:
            env.close()

    @check("api", tier=CheckTier.ADVISORY)
    def spec_drives_world(self) -> None:
        env = self.factory()
        try:
            specs = [to_wire(env.unwrapped.task.reset_options(seed)) for seed in (0, 1)]
            if specs[0] == specs[1]:
                raise Skip("the task ignores the seed, so there is only one layout")
            fingerprints = []
            for seed, spec in enumerate(specs):
                _, info = env.reset(seed=seed)
                fingerprints.append(info["fingerprint"])
                built = info["reset"].get("built")
                if built is None:
                    continue
                ignored = sorted(
                    k for k in spec
                    if k != "speed" and not _same(spec[k], built.get(k))
                )
                if ignored:
                    raise AssertionError(
                        f"the bridge's info.built differs from the reset options in "
                        f"{ignored}; build exactly what the task sends"
                    )
            if fingerprints[0] == fingerprints[1]:
                raise AssertionError(
                    "two different reset specs built worlds with the same fingerprint; the "
                    "bridge must build what reset sends (no task data in bridge code) and "
                    "fingerprint the built layout"
                )
        finally:
            env.close()

    @check("api", tier=CheckTier.CLAIMED)
    def deterministic_trace(self) -> None:
        if not self.capabilities.deterministic:
            raise Skip("adapter does not claim determinism")
        traces = []
        actions: list[Any] = []
        for trial in range(2):
            env = self.factory()
            try:
                obs, info = env.reset(seed=123)
                if trial == 0:
                    env.action_space.seed(123)
                    actions = [deepcopy(_sample_action(env)) for _ in range(3)]
                trace = [(_tree(obs), _no_clock(_tree(info)))]
                for action in actions:
                    *values, info = env.step(action)
                    trace.append((_tree(tuple(values)), _no_clock(_tree(info))))
                    if values[2] or values[3]:
                        break
                traces.append(trace)
            finally:
                env.close()
        if traces[0] != traces[1]:
            raise AssertionError(
                "same seed and action trace produced different transitions"
            )

    @check("api", tier=CheckTier.CLAIMED)
    def reset_observation(self) -> None:
        if not self.capabilities.deterministic:
            raise Skip("adapter does not claim determinism")
        env = self.factory()
        try:
            env.action_space.seed(11)
            initial, _ = env.reset(seed=11)
            env.step(_sample_action(env))
            restored, _ = env.reset(seed=11)
            if _tree(initial) != _tree(restored):
                raise AssertionError("reset leaked task state")
        finally:
            env.close()

    @check("api", tier=CheckTier.REQUIRED)
    def close_idempotent(self) -> None:
        env = self.factory()
        env.reset(seed=0)
        env.close()
        env.close()

    @cached_property
    def frames(self) -> list[tuple[Any, bytes, str]]:
        """Random-play (state, frame, text), shared with TimingChecks when timing also runs."""

        timing_selected = self.only is None or bool(
            self.only & {"schedule", "frame_rate", "frame_age"}
        )
        if timing_selected and self.timing_checks.steps >= self.frame_steps:
            self.timing_checks.runs
            if self.timing_checks.recorded_frames:
                return self.timing_checks.recorded_frames

        env = self.factory()
        try:
            rollout = Rollout(env)
            rollout.reset(3)
            pairs = [rollout.observation]
            for _ in range(self.frame_steps):
                rollout.step(_sample_action(env))
                pairs.append(rollout.observation)
                if rollout.episode.done:
                    rollout.reset()
                    pairs += [None, rollout.observation]
        finally:
            env.close()
        return [
            (None, b"", "")
            if o is None
            else (
                visible_state(_tree(o.get("state"))),
                o["pixels"].tobytes() if isinstance(o, dict) and "pixels" in o else b"",
                o.get("text", "") if isinstance(o, dict) else "",
            )
            for o in pairs
        ]

    def _stale_share(self, field: int) -> tuple[int, int]:
        """(state changes, how many left the observation field unchanged)."""

        moved = stale = 0
        for a, b in zip(self.frames, self.frames[1:]):
            if a[0] is None or b[0] is None or a[0] == b[0]:
                continue
            if field == 1 and (not a[1] or not b[1]):
                continue
            moved += 1
            stale += a[field] == b[field]
        if not moved:
            raise Skip("the state never changed under random play")
        return moved, stale

    @check("observations", tier=CheckTier.REQUIRED)
    def frames_change(self) -> None:
        has_pixels = any(frame for _, frame, _ in self.frames)
        if not has_pixels:
            raise Skip("environment provides no pixels")
        distinct = {frame for _, frame, _ in self.frames if frame}
        if len(distinct) < 2:
            raise AssertionError(
                f"all {len(self.frames)} frames are identical under random play; send the "
                "rendered game view, not a placeholder"
            )

    @check("observations", tier=CheckTier.ADVISORY)
    def frames_follow_state(self) -> None:
        if not any(frame for _, frame, _ in self.frames):
            raise Skip("environment provides no pixels")
        moved, stale = self._stale_share(1)
        if stale > 0.2 * moved:
            raise AssertionError(
                f"the frame stayed identical on {stale} of {moved} steps where the state "
                "changed; render after applying the action and send that frame"
            )

    @check("observations", tier=CheckTier.ADVISORY)
    def text_follows_state(self) -> None:
        moved, stale = self._stale_share(2)
        if stale > 0.5 * moved:
            raise AssertionError(
                f"the text stayed identical on {stale} of {moved} steps where the state "
                "changed; describe(state) must say what changed (position, health, ...)"
            )

    @check("observations", tier=CheckTier.REQUIRED)
    def action_effect(self) -> dict[str, bool]:
        """Toggle each active control axis away from `noop_action` and verify at least one of
        `(state, events, pixels)` responds compared to a `noop_action` baseline."""
        from vidyagym.gym.input_space import CORE_STANDARD_CONTROLS, is_standard_action_space

        env = self.factory()
        try:
            noop = getattr(env, "noop_action", None)
            if noop is None or not isinstance(env.action_space, gym.spaces.Dict):
                raise Skip("requires Dict action space with noop_action")
            obs0, _ = env.reset(seed=7)
            if getattr(env, "legal_actions", None) is not None:
                raise Skip("dynamic legal_actions verified via random_signal")

            active = tuple(getattr(env, "active_controls", ()) or ())
            is_standard = is_standard_action_space(env.action_space)
            if active:
                unknown = [k for k in active if k not in env.action_space.spaces]
                if unknown:
                    raise AssertionError(
                        f"input.active_controls lists unknown action key(s): {unknown}"
                    )
                keys_to_test = active
                require_all = True
            elif is_standard:
                keys_to_test = tuple(
                    k for k in CORE_STANDARD_CONTROLS if k in env.action_space.spaces
                )
                require_all = False
            else:
                keys_to_test = tuple(env.action_space.spaces.keys())
                require_all = True

            noop_trace, noop_drift = _step_window_trace(env, obs0, noop, steps=3)
            dead: list[str] = []
            results: dict[str, bool] = {}
            for key in keys_to_test:
                space = env.action_space.spaces[key]
                alt_val = _alt_action_value(space, noop[key])
                alt = {**noop, key: alt_val}
                changed = _control_changed_from_reset(
                    env,
                    alt,
                    noop_trace=noop_trace,
                    noop_drift=noop_drift,
                )
                if not changed:
                    changed = _control_changed_after_warmup(
                        env, noop, alt, noop_drift=noop_drift
                    )
                results[key] = changed
                if not changed:
                    dead.append(key)
            if require_all and dead:
                raise AssertionError(
                    f"dead control(s) with no observable effect on state, events, or pixels: "
                    f"{dead}"
                )
            if not require_all and not any(results.values()):
                raise AssertionError(
                    f"none of the core standard controls ({list(keys_to_test)}) produced an "
                    "observable effect on state, events, or pixels; verify window focus, "
                    "input.mode, and set input.active_controls in vidyagym.yaml"
                )
            return results
        finally:
            env.close()


def qualify(adapter_id: str, **settings: Any) -> QualificationReport:
    """Run `Qualification` (see its settings) on `adapter_id` or `adapter_id/task`."""

    return Qualification(adapter_id, **settings).run()


def load_report(path: str | Path) -> QualificationReport:
    """Load a previously saved qualification JSON report."""
    import json

    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    saved.pop("ok", None)
    return QualificationReport.model_validate(saved)


def run_qualification(
    environment: str,
    *,
    fault: str | None = None,
    output: Path | None = None,
    steps: int = 10,
    episodes: int = 5,
    runs: Path | None = None,
    validity: bool = True,
    require_solvable: bool = False,
    options: dict[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
    identity: QualificationIdentity | None = None,
    only: Sequence[str] | None = None,
) -> QualificationReport:
    """Run qualification with optional progress logging and JSON output writing."""
    import json
    from vidyagym.checks import report_json
    from vidyagym.gym.session import runs_dir

    opts = dict(options or {})
    if fault:
        opts["fault"] = fault
    logger = logging.getLogger("vidyagym.qualify")
    if on_progress is not None and not logger.handlers:
        progress = logging.Handler()
        progress.emit = lambda record: on_progress(f"[qualify] {record.getMessage()}")  # type: ignore[method-assign]
        logger.addHandler(progress)
        logger.setLevel(logging.INFO)
    report = qualify(
        environment,
        options=opts,
        steps=steps,
        validity=(
            ValidityConfig(episodes=episodes, require_solvable=require_solvable)
            if validity
            else False
        ),
        runs=runs or runs_dir(environment),
        identity=identity,
        only=only,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report_json(report), indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    return report
