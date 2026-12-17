"""`vidyagym trace verify`: check a saved rollout on its own, with no game running.

| Check | Passes when |
|---|---|
| `complete` | the header has the resolved `Timing`; every step has `t` and every timing field |
| `clock` | `t` increases; periods stay within `(1 + max_overrun) x period` unless marked late
  (`until: period`), or last at least a period and at most `step_timeout_s` (`until: ready`) |
| `limits` | each step's `ok` flag is what the header's limits give for the recorded numbers |
| `sequence` | `action_seq` has no gaps, `epoch` is the reset's, events are in order and each falls
  between the previous step's `t` and its own |
| `fresh` | frames are younger than a period; with `frames`, the frame never stays the same while
  the state (its text values aside) changes `FROZEN_STEPS` steps in a row |
| `replay` | the task, fed the trace offline, gives the same rewards and terminations |
| `start` | each reset state passes the task's `start_matches(state)`, if it declares one |
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym

from vidyagym.checks import CheckSuite, Fail, Skip, check, visible_state
from vidyagym.gym.traces.io import (
    ERROR_REASONS,
    episodes,
    read_trace,
    replay,
    restart_episodes,
)
from vidyagym.gym.meter import FIELDS, Meter
from vidyagym.gym.timing import Timing, TimingError
from vidyagym.gym.validation import (
    EVENT_TOLERANCE_S,
    OrderingViolation,
    validate_epoch,
    validate_events,
    validate_next_action,
)
from vidyagym.schemas import Report

TOLERANCE_S = EVENT_TOLERANCE_S
REWARD_TOLERANCE = 1e-6
FROZEN_STEPS = 5
"""State changes in a row with an unchanged frame that count as a frozen capture."""


class TraceReport(Report):
    trace: str
    environment: str | None = None
    episodes: int = 0
    steps: int = 0
    timing_sources: tuple[str, ...] = ()


class TraceVerify(CheckSuite):
    """The checks above on one trace. `task` (a factory) and `observation_space` replace the
    ones the header's environment would load from the installed package."""

    report_kind = TraceReport

    def __init__(
        self,
        path: str | Path | list[dict[str, Any]],
        *,
        frames: bool = False,
        task: Callable[[], Any] | None = None,
        observation_space: gym.Space | None = None,
        name: str | None = None,
    ):
        """`path` is a trace file, a session recording, or a trace's lines (named `name`)."""

        if isinstance(path, list):
            self.path, self.lines = Path(name or "<trace>"), path
        else:
            self.path = Path(path)
            self.lines = read_trace(self.path)
        self.frames = frames
        self.task_factory = task
        self.observation_space = observation_space
        self.head = next((line for line in self.lines if line.get("type") == "header"), None)
        self.episodes = list(episodes(self.lines))
        self.timing: Timing | None = None

    def report_fields(self) -> dict[str, Any]:
        head = self.head or {}
        return {
            "trace": str(self.path),
            "environment": head.get("environment"),
            "episodes": len(self.episodes),
            "steps": sum(len(steps) for _, steps in self.episodes),
            "timing_sources": tuple(head.get("timing_sources") or ()),
        }

    def _steps(self, *, evaluated: bool = False) -> list[dict[str, Any]]:
        return [
            step
            for _, steps in self.episodes
            for step in steps
            if not (evaluated and step.get("reason") in ERROR_REASONS)
        ]

    @check("read")
    def complete(self) -> str:
        if self.head is None:
            raise Fail("the trace has no header line (record it with this VidyaGym)")
        try:
            self.timing = Timing.from_dict(self.head.get("timing") or {})
        except TimingError as exc:
            raise Fail(f"header timing is invalid: {exc}") from None
        if not self.head.get("timing"):
            raise Fail("the header has no resolved timing")
        if not self.episodes:
            raise Fail("the trace has no reset line")
        for n, step in enumerate(self._steps(evaluated=True)):
            if not isinstance(step.get("t"), (int, float)):
                raise Fail(f"step {n} has no time t")
            timing = step.get("timing")
            if not isinstance(timing, dict):
                raise Fail(f"step {n} has no timing measurements")
            missing = [name for name in (*FIELDS, "ok") if name not in timing]
            if missing:
                raise Fail(f"step {n} timing is missing {', '.join(missing)}")
        detail = f"{len(self.episodes)} episodes, {len(self._steps())} steps"
        restarts = restart_episodes(self.lines)
        if restarts:
            detail += f"; the bridge reconnected before episode {', '.join(map(str, restarts))}"
        return detail

    @check("checks")
    def clock(self) -> dict[str, float]:
        t = self._timing()
        periods, late = [], 0
        for episode, (reset, steps) in enumerate(self.episodes):
            previous = reset.get("t") or 0.0
            for n, step in enumerate(steps):
                if step.get("reason") in ERROR_REASONS:
                    continue
                if step["t"] <= previous:
                    raise Fail(
                        f"episode {episode} step {n}: t {step['t']:.4f}s does not follow "
                        f"{previous:.4f}s"
                    )
                previous = step["t"]
                timing = step["timing"]
                period = timing.get("time_step_duration")
                late += bool(timing.get("late"))
                if period is None:
                    continue
                periods.append(period)
                if t.until == "period" and not timing.get("late"):
                    longest = (1 + t.max_overrun) * t.period + TOLERANCE_S
                    if period > longest:
                        raise Fail(
                            f"episode {episode} step {n} lasted {period * 1000:.1f} ms, over "
                            f"{longest * 1000:.1f} ms, and is not marked late"
                        )
                if t.until == "ready":
                    if period < t.period - TOLERANCE_S:
                        raise Fail(
                            f"episode {episode} step {n} lasted {period * 1000:.1f} ms, under "
                            f"one period ({t.period * 1000:.0f} ms)"
                        )
                    timeout = (self.head or {}).get("step_timeout_s")
                    step_s = timing.get("step_duration") or 0.0
                    if timeout is not None and step_s > timeout + t.period:
                        raise Fail(
                            f"episode {episode} step {n} took {step_s:.1f}s, over "
                            f"step_timeout_s {timeout:g}s"
                        )
        count = max(len(self._steps(evaluated=True)), 1)
        mean = sum(periods) / len(periods) if periods else 0.0
        return {"mean_period_ms": mean * 1000, "late_fraction": late / count}

    @check("checks")
    def limits(self) -> str:
        t = self._timing()
        broken = 0
        for episode, (_, steps) in enumerate(self.episodes):
            meter = Meter(t)
            for n, step in enumerate(steps):
                if step.get("reason") in ERROR_REASONS:
                    continue
                timing = step["timing"]
                meter.latency = timing.get("latency")
                verdict = meter.record(timing)
                if verdict["ok"] != timing["ok"]:
                    raise Fail(
                        f"episode {episode} step {n} says ok={timing['ok']}, but its numbers "
                        f"give ok={verdict['ok']} ({', '.join(verdict.get('violations', [])) or 'none'})"
                    )
                broken += not timing["ok"]
        if broken:
            return f"flags agree; {broken} steps broke limits (on_violation={t.on_violation})"
        return "flags agree; no limits broken"

    @check("checks")
    def sequence(self) -> str:
        events = 0
        for episode, (reset, steps) in enumerate(self.episodes):
            epoch, seq, event_seq = reset.get("epoch"), None, -1
            previous_t = reset.get("t") or 0.0
            for n, step in enumerate(steps):
                if step.get("reason") in ERROR_REASONS:
                    continue
                where = f"episode {episode} step {n}"
                try:
                    validate_epoch(step.get("epoch"), epoch)
                    seq = validate_next_action(step.get("action_seq"), seq)
                    batch = step.get("events", [])
                    event_seq = validate_events(
                        batch,
                        previous_seq=event_seq,
                        epoch=step.get("epoch"),
                        t_start=previous_t,
                        t_end=step["t"],
                    )
                    events += len(batch)
                except OrderingViolation as exc:
                    raise Fail(f"{where}: {exc}") from None
                previous_t = step["t"]
        return f"{events} events in order"

    @check("checks")
    def fresh(self) -> str:
        t = self._timing()
        steps = self._steps(evaluated=True)
        budget = t.limits.max_late_fraction * max(len(steps), 1)
        ages = [s["timing"].get("frame_age") for s in steps]
        stale = sum(1 for age in ages if age is not None and age >= t.period)
        if stale > budget:
            raise Fail(f"{stale} of {len(steps)} frames were a period or more old")
        detail = (
            f"frame ages under a period on {len(steps) - stale}/{len(steps)} steps"
            if any(age is not None for age in ages)
            else "no frame ages reported"
        )
        if not self.frames:
            return detail
        frozen, longest, changes = 0, 0, 0

        def _state_of(rec: dict[str, Any]) -> Any:
            obs = rec.get("observation") or {}
            if isinstance(obs, dict) and "state" not in obs and obs:
                return {
                    k: visible_state(v.get("state") if isinstance(v, dict) else v)
                    for k, v in obs.items()
                }
            return visible_state(obs.get("state") if isinstance(obs, dict) else obs)

        def _frame_sig(rec: dict[str, Any]) -> Any:
            per_agent = rec.get("frames")
            if isinstance(per_agent, dict) and per_agent:
                return tuple(sorted((str(k), v) for k, v in per_agent.items()))
            return rec.get("frame")

        def _pixels_frozen_exempt(rec: dict[str, Any]) -> bool:
            info = rec.get("info")
            if isinstance(info, dict) and info.get("pixels_live") is False:
                return True
            return False

        for reset, episode_steps in self.episodes:
            before, run = reset, 0
            for step in episode_steps:
                cur_sig = _frame_sig(step)
                prev_sig = _frame_sig(before)
                if cur_sig is None or prev_sig is None:
                    raise Fail("recorded without frame hashes; record with --frames")
                state_changed = _state_of(step) != _state_of(before)
                if state_changed and not _pixels_frozen_exempt(step):
                    changes += 1
                    run = run + 1 if cur_sig == prev_sig else 0
                    longest = max(longest, run)
                    frozen += run == FROZEN_STEPS
                before = step
        if frozen:
            raise Fail(
                f"the frame stayed the same while the state changed {longest} steps in a row "
                "(the capture is frozen or not following the game)"
            )
        return f"{detail}; frames followed {changes} state changes"

    @check("checks")
    def replay(self) -> str:
        task, space = self._task()
        recorded = self._steps(evaluated=True)
        results = replay(task, self.lines, space)
        if len(results) != len(recorded):
            raise Fail(f"replay gave {len(results)} results for {len(recorded)} steps")
        for n, (result, step) in enumerate(zip(results, recorded, strict=True)):
            rec_reward = step["reward"]
            if isinstance(rec_reward, dict):
                agents = tuple(rec_reward.keys())
                replayed_map = result.rewards(agents)
                for aid, expected in rec_reward.items():
                    got = float(replayed_map[aid])
                    if abs(got - float(expected)) > REWARD_TOLERANCE * max(1.0, abs(float(expected))):
                        raise Fail(
                            f"step {n} ({aid}): replayed reward {got:.6g}, recorded {float(expected):.6g}"
                        )
            else:
                if abs(result.reward - float(rec_reward)) > REWARD_TOLERANCE * max(1.0, abs(float(rec_reward))):
                    raise Fail(
                        f"step {n}: replayed reward {result.reward:.6g}, recorded {float(rec_reward):.6g}"
                    )
            if bool(result.is_done) != bool(step["terminated"]) and step.get("reason") not in (
                "time_limit",
                "timing",
            ):
                raise Fail(
                    f"step {n}: replayed terminated={result.is_done}, recorded "
                    f"{step['terminated']}"
                )
        return f"{len(results)} rewards and terminations reproduced"

    @check("checks")
    def start(self) -> str:
        task, space = self._task()
        matches = getattr(task, "start_matches", None)
        if not callable(matches):
            raise Skip("the task declares no start_matches(state)")
        state_space = space["state"] if isinstance(space, gym.spaces.Dict) and "state" in space.spaces else None
        from vidyagym.gym.codec import from_wire

        for episode, (reset, _) in enumerate(self.episodes):
            task.reset_options(reset.get("seed"))
            obs = reset.get("observation") or {}
            if isinstance(obs, dict) and "state" in obs:
                state = obs.get("state")
            elif isinstance(obs, dict) and obs:
                first = next(iter(obs.values()))
                state = first.get("state") if isinstance(first, dict) else first
            else:
                state = obs
            if state_space is not None:
                state = from_wire(state, state_space)
            verdict = matches(state)
            if verdict is not True and verdict not in (None, ""):
                problem = verdict if isinstance(verdict, str) else "does not match"
                raise Fail(f"episode {episode}: the reset state {problem}")
        return f"{len(self.episodes)} resets match the configured start"

    def _timing(self) -> Timing:
        if self.timing is None:
            raise Fail("no timing (see complete)")
        return self.timing

    def _task(self) -> tuple[Any, gym.Space | None]:
        if self.task_factory is not None:
            return self.task_factory(), self.observation_space
        environment = (self.head or {}).get("environment")
        if not environment or "/" not in environment:
            raise Skip("the header names no adapter/task; pass the task to verify")
        from vidyagym.gym.registry import AdapterNotFound, get_plugin
        from vidyagym.schemas import AdapterConfig

        adapter_id, task_id = environment.split("/", 1)
        try:
            plugin = get_plugin(adapter_id)
        except (AdapterNotFound, ModuleNotFoundError) as exc:
            raise Skip(f"{adapter_id} is not installed: {exc}") from None
        kwargs = (self.head or {}).get("task_kwargs") or {}
        space = self.observation_space
        if space is None:
            adapter = plugin.create_adapter(
                AdapterConfig(game=adapter_id, task=task_id, timing=self.head.get("timing") or {})
            )
            space = adapter.observation_space
            adapter.close()
        return plugin.create_task(task_id, **kwargs), space


def verify_trace(path: str | Path | list[dict[str, Any]], **settings: Any) -> TraceReport:
    """Run `TraceVerify` (see its settings) on one trace or session recording."""

    return TraceVerify(path, **settings).run()  # type: ignore[return-value]


def format_verify_reports(reports: list[TraceReport]) -> list[str]:
    """Format one or more trace verification reports for text output."""
    from vidyagym.checks import format_report

    lines: list[str] = []
    for report in reports:
        sources = " -> ".join(report.timing_sources) or "unknown"
        lines.append(
            f"{report.trace}: {report.environment} {report.episodes} episodes, "
            f"{report.steps} steps, timing {sources}"
        )
        lines.extend(f"  {line}" for line in format_report(report))
    lines.append("TRACES OK" if all(r.passed for r in reports) else "TRACES FAILED")
    return lines
