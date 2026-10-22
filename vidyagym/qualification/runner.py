"""Executable adapter qualification; reports are produced by tests, never by an agent."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from gymnasium.utils.env_checker import check_env

from vidyagym import __version__
from vidyagym.api import make, split_env_id
from vidyagym.bridge.codec import to_wire
from vidyagym.qualification.validity import (
    VALIDITY_CHECKS,
    ValidityConfig,
    validity_checks,
)
from vidyagym.runtime import VidyaEnv
from vidyagym.schemas import (
    CapabilitySet,
    QualificationCheck,
    QualificationReport,
    QualificationStatus,
)

log = logging.getLogger("vidyagym.qualify")


class Skip(Exception):
    """Raised by a check that does not apply to the adapter's claims."""


def _run(name: str, check: Callable[[], None]) -> QualificationCheck:
    began = time.monotonic()
    try:
        check()
        result = QualificationCheck(name=name, status=QualificationStatus.PASSED)
    except Skip as exc:
        result = QualificationCheck(
            name=name, status=QualificationStatus.SKIPPED, detail=str(exc)
        )
    except Exception as exc:
        result = QualificationCheck(
            name=name,
            status=QualificationStatus.FAILED,
            detail=f"{type(exc).__name__}: {exc}",
        )
    log.info("%s %s (%.1fs)", result.status.value, name, time.monotonic() - began)
    return result


def _skipped(name: str, why: str) -> QualificationCheck:
    return QualificationCheck(name=name, status=QualificationStatus.SKIPPED, detail=why)


def _same(a: Any, b: Any) -> bool:
    """JSON values equal up to float rounding (a bridge may echo 2 as 2.0)."""

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers):
        return (
            not isinstance(a, bool) and not isinstance(b, bool) and math.isclose(a, b)
        )
    return a == b


def _no_epoch(tree: Any) -> Any:
    """Drop `epoch` fields: they count resets on a reused game and are not game state."""

    if isinstance(tree, dict):
        return {k: _no_epoch(v) for k, v in tree.items() if k != "epoch"}
    if isinstance(tree, list):
        return [_no_epoch(item) for item in tree]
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


def qualify(
    adapter_id: str,
    *,
    task: str | None = None,
    options: dict[str, Any] | None = None,
    steps: int = 10,
    frame_steps: int = 60,
    validity: ValidityConfig | bool | None = None,
    witnesses: Sequence[dict[str, Any]] = (),
) -> QualificationReport:
    """Run staged checks: protocol, API, frames, rollouts, then task validity.

    A stage runs only if the previous ones passed. Checks gated on unclaimed capabilities are
    skipped. `validity=False` stops after the rollout stage; `witnesses` are recordings from
    `vidyagym play`.
    """

    adapter_id, task = split_env_id(adapter_id, task)
    options = options or {}

    def factory() -> VidyaEnv:
        return make(adapter_id, task=task, **options)

    capabilities = CapabilitySet()
    # The first check launches the game (proving a cold start when none is running); later
    # checks reuse it instead of relaunching a slow game for every check.
    game: Any = None

    def reset_and_observe() -> None:
        nonlocal capabilities, game
        env = factory()
        try:
            observation, info = env.reset(seed=0)
            capabilities = env.capabilities
            detach = getattr(env.adapter, "detach", None)
            if callable(detach) and options.get("attach") is not False:
                game = detach()
            if observation not in env.observation_space:
                raise AssertionError("reset observation is outside observation_space")
            if not isinstance(info, dict):
                raise AssertionError("reset info must be a dict")
        finally:
            env.close()

    def gymnasium_api() -> None:
        env = factory()
        try:
            if capabilities.deterministic:
                check_env(env, skip_render_check=True)
                return
            env.reset(seed=0)
            for _ in range(3):
                result = env.step(env.action_space.sample())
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
                if terminated or truncated:
                    break
        finally:
            env.close()

    def reset_fingerprint() -> None:
        env = factory()
        try:
            env.action_space.seed(11)
            _, first = env.reset(seed=11)
            if first["fingerprint"] is None:
                raise AssertionError("reset() must return a state fingerprint")
            for _ in range(3):
                *_, terminated, truncated, _ = env.step(env.action_space.sample())
                if terminated or truncated:
                    break
            _, second = env.reset(seed=11)
            if first["fingerprint"] != second["fingerprint"]:
                raise AssertionError(
                    f"same-seed resets produced different fingerprints: "
                    f"{first['fingerprint']} != {second['fingerprint']}"
                )
        finally:
            env.close()

    def spec_drives_world() -> None:
        env = factory()
        try:
            specs = [to_wire(env.task.reset_options(seed)) for seed in (0, 1)]
            if specs[0] == specs[1]:
                raise Skip("the task ignores the seed, so there is only one layout")
            fingerprints = []
            for seed, spec in enumerate(specs):
                _, info = env.reset(seed=seed)
                fingerprints.append(info["fingerprint"])
                built = info["reset"].get("built")
                if built is None:
                    continue
                ignored = sorted(k for k in spec if not _same(spec[k], built.get(k)))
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

    def deterministic_trace() -> None:
        if not capabilities.deterministic:
            raise Skip("adapter does not claim determinism")
        traces = []
        actions: list[Any] = []
        for trial in range(2):
            env = factory()
            try:
                if trial == 0:
                    env.action_space.seed(123)
                    actions = [deepcopy(env.action_space.sample()) for _ in range(3)]
                obs, info = env.reset(seed=123)
                trace = [_no_epoch(_tree((obs, info)))]
                for action in actions:
                    transition = env.step(action)
                    trace.append(_no_epoch(_tree(transition)))
                    if transition[2] or transition[3]:
                        break
                traces.append(trace)
            finally:
                env.close()
        if traces[0] != traces[1]:
            raise AssertionError(
                "same seed and action trace produced different transitions"
            )

    def reset_observation() -> None:
        if not capabilities.deterministic:
            raise Skip("adapter does not claim determinism; fingerprints are checked")
        env = factory()
        try:
            env.action_space.seed(11)
            initial, _ = env.reset(seed=11)
            env.step(env.action_space.sample())
            restored, _ = env.reset(seed=11)
            if _tree(initial) != _tree(restored):
                raise AssertionError("reset leaked task state")
        finally:
            env.close()

    def reward_accounting() -> None:
        env = factory()
        try:
            env.action_space.seed(7)
            env.reset(seed=7)
            for _ in range(steps):
                _, reward, terminated, truncated, info = env.step(
                    env.action_space.sample()
                )
                replayed = float(sum(info.get("reward_terms", {}).values()))
                if not np.isclose(reward, replayed):
                    raise AssertionError(
                        f"online reward {reward} != replayed terms {replayed}"
                    )
                if truncated and info.get("truncation_reason") != "time_limit":
                    raise AssertionError(
                        f"healthy trace truncated: {info.get('error', info)}"
                    )
                if terminated or truncated:
                    break
        finally:
            env.close()

    def close_idempotent() -> None:
        env = factory()
        env.reset(seed=0)
        env.close()
        env.close()

    trace: list[tuple[Any, bytes]] = []

    def frames() -> list[tuple[Any, bytes, str]]:
        """Random-play (state, frame, text), one rollout shared by the observation checks."""

        if trace:
            return trace
        env = factory()
        try:
            env.action_space.seed(3)
            observation, _ = env.reset(seed=3)
            pairs = [observation]
            for _ in range(frame_steps):
                observation, _, terminated, truncated, _ = env.step(
                    env.action_space.sample()
                )
                pairs.append(observation)
                if terminated or truncated:
                    observation, _ = env.reset()
                    pairs.append(None)
                    pairs.append(observation)
        finally:
            env.close()
        trace.extend(
            (
                (None, b"", "")
                if o is None
                else (_tree(o.get("state")), o["pixels"].tobytes(), o["text"])
            )
            for o in pairs
        )
        return trace

    def stale_share(field: int) -> tuple[int, int]:
        """(state changes, how many left the observation field unchanged)."""

        moved = stale = 0
        for a, b in zip(frames(), frames()[1:]):
            if not a[1] or not b[1] or a[0] == b[0]:
                continue
            moved += 1
            stale += a[field] == b[field]
        if not moved:
            raise Skip("the state never changed under random play")
        return moved, stale

    def frames_change() -> None:
        distinct = {frame for _, frame, _ in frames() if frame}
        if len(distinct) < 2:
            raise AssertionError(
                f"all {len(frames())} frames are identical under random play; send the "
                "rendered game view, not a placeholder"
            )

    def frames_follow_state() -> None:
        moved, stale = stale_share(1)
        if stale > 0.2 * moved:
            raise AssertionError(
                f"the frame stayed identical on {stale} of {moved} steps where the state "
                "changed; render after applying the action and send that frame"
            )

    def text_follows_state() -> None:
        moved, stale = stale_share(2)
        if stale > 0.5 * moved:
            raise AssertionError(
                f"the text stayed identical on {stale} of {moved} steps where the state "
                "changed; describe(state) must say what changed (position, health, ...)"
            )

    api = [
        ("gymnasium_api", gymnasium_api),
        ("reset_fingerprint", reset_fingerprint),
        ("spec_drives_world", spec_drives_world),
        ("deterministic_trace", deterministic_trace),
        ("reset_observation", reset_observation),
        ("close_idempotent", close_idempotent),
    ]
    if adapter_id == "dummy":
        api += _dummy_reference_checks(options)
    stages = [
        ("protocol", [("reset", reset_and_observe)]),
        ("api", api),
        (
            "observations",
            [
                ("frames_change", frames_change),
                ("frames_follow_state", frames_follow_state),
                ("text_follows_state", text_follows_state),
            ],
        ),
        ("rollouts", [("reward_accounting", reward_accounting)]),
    ]
    checks: list[QualificationCheck] = []
    failed_stage: str | None = None
    try:
        for stage, items in stages:
            for name, check in items:
                checks.append(
                    _skipped(name, f"{failed_stage} stage failed")
                    if failed_stage
                    else _run(name, check)
                )
            if not failed_stage and any(
                c.status == QualificationStatus.FAILED for c in checks
            ):
                failed_stage = stage
        if validity is not False:
            if failed_stage:
                checks += [
                    _skipped(name, f"{failed_stage} stage failed")
                    for name in VALIDITY_CHECKS
                ]
            else:
                config = validity if isinstance(validity, ValidityConfig) else None
                checks += validity_checks(factory, config, witnesses)
    finally:
        if game is not None:
            game.stop()

    return QualificationReport(
        adapter_id=adapter_id,
        task=task,
        vidyagym_version=__version__,
        capabilities=capabilities,
        checks=tuple(checks),
    )


def _dummy_reference_checks(
    options: dict[str, Any],
) -> list[tuple[str, Callable[[], None]]]:
    def action_oracle() -> None:
        env = make("dummy/counter", **options)
        try:
            env.reset(seed=5)
            observation, _, terminated, truncated, info = env.step(1)
            if truncated:
                raise AssertionError(f"first transition truncated: {info}")
            if terminated:
                raise AssertionError("counter terminated before reaching its target")
            if int(observation["state"]["counter"][0]) != 1:
                raise AssertionError(
                    "increment action did not affect the following observation"
                )
            event = info["events"][-1]
            if event["kind"] != "CounterChanged" or event["payload"]["new"] != 1:
                raise AssertionError("counter event does not describe the transition")
        finally:
            env.close()

    def crash_truncation() -> None:
        env = make("dummy/counter", fault="crash")
        try:
            env.reset(seed=5)
            _, reward, terminated, truncated, info = env.step(1)
            if reward != 0 or terminated or not truncated:
                raise AssertionError(
                    "adapter crash did not produce a zero-reward truncation"
                )
            if info.get("truncation_reason") != "adapter_error":
                raise AssertionError("adapter crash has no typed truncation reason")
        finally:
            env.close()

    def reset_oracle() -> None:
        env = make("dummy/counter", **options)
        try:
            env.reset(seed=5)
            env.step(1)
            observation, _ = env.reset(seed=5)
            if int(observation["state"]["counter"][0]) != 0:
                raise AssertionError("counter state leaked across reset")
        finally:
            env.close()

    return [
        ("dummy_action_oracle", action_oracle),
        ("dummy_reset_oracle", reset_oracle),
        ("crash_becomes_truncation", crash_truncation),
    ]
