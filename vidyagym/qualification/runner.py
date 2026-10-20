"""Executable adapter qualification; reports are produced by tests, never by an agent."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
from gymnasium.utils.env_checker import check_env

from vidyagym.api import make
from vidyagym.schemas import (
    QualificationCheck,
    QualificationReport,
    QualificationStatus,
)


def _passed(name: str, detail: str | None = None) -> QualificationCheck:
    return QualificationCheck(
        name=name,
        status=QualificationStatus.PASSED,
        detail=detail,
    )


def _failed(name: str, exc: BaseException | str) -> QualificationCheck:
    return QualificationCheck(
        name=name,
        status=QualificationStatus.FAILED,
        detail=str(exc),
    )


def _run(name: str, check: Callable[[], None]) -> QualificationCheck:
    try:
        check()
    except Exception as exc:
        return _failed(name, exc)
    return _passed(name)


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
) -> QualificationReport:
    """Run core conformance checks against a fresh adapter instance per check."""

    if "/" in adapter_id:
        shorthand_adapter, shorthand_task = adapter_id.split("/", 1)
        if task is not None and task != shorthand_task:
            raise ValueError("task was provided twice with different values")
        adapter_id, task = shorthand_adapter, shorthand_task
    options = options or {}

    def factory(**extra: Any):
        return make(adapter_id, task=task, **options, **extra)

    def api_contract() -> None:
        env = factory()
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def deterministic_trace() -> None:
        traces = []
        actions: list[Any] = []
        for trial in range(2):
            env = factory()
            try:
                if trial == 0:
                    env.action_space.seed(123)
                    actions = [deepcopy(env.action_space.sample()) for _ in range(3)]
                obs, info = env.reset(seed=123)
                trace = [(_tree(obs), _tree(info))]
                for action in actions:
                    transition = env.step(action)
                    trace.append(_tree(transition))
                    if transition[2] or transition[3]:
                        break
                traces.append(trace)
            finally:
                env.close()
        if traces[0] != traces[1]:
            raise AssertionError(
                "same seed and action trace produced different transitions"
            )

    def reset_reproducibility() -> None:
        env = factory()
        try:
            env.action_space.seed(11)
            action = env.action_space.sample()
            initial, _ = env.reset(seed=11)
            env.step(action)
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
            for _ in range(10):
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                replayed = float(sum(info["reward_terms"].values()))
                if reward != replayed:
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

    checks = [
        _run("gymnasium_api", api_contract),
        _run("deterministic_trace", deterministic_trace),
        _run("reset_reproducibility", reset_reproducibility),
        _run("reward_accounting", reward_accounting),
    ]

    if adapter_id == "dummy":
        checks.extend(_dummy_reference_checks(options))

    return QualificationReport(adapter_id=adapter_id, checks=tuple(checks))


def _dummy_reference_checks(options: dict[str, Any]) -> list[QualificationCheck]:
    def action_oracle() -> None:
        env = make("dummy/counter", **options)
        try:
            env.reset(seed=5)
            observation, _, terminated, truncated, info = env.step(1)
            if truncated:
                raise AssertionError(f"first transition truncated: {info}")
            if terminated:
                raise AssertionError("counter terminated before reaching its target")
            if int(observation["counter"][0]) != 1:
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
            if int(observation["counter"][0]) != 0:
                raise AssertionError("counter state leaked across reset")
        finally:
            env.close()

    return [
        _run("dummy_action_oracle", action_oracle),
        _run("dummy_reset_oracle", reset_oracle),
        _run("crash_becomes_truncation", crash_truncation),
    ]
