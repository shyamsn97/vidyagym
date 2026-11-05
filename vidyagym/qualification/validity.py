"""Task-validity checks: doing nothing, random play, and recorded runs of an agent playing.

Doing nothing must earn nothing, random play must see a dense, varying reward without winning
too easily, and an agent's recorded runs (`vidyagym session`) must show the task can be won and
that winning out-earns everything else. See docs/TASK_VALIDATION.md.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vidyagym.checks import Checklist, CheckSuite, Fail, Skip, check
from vidyagym.rollout import Episode, Rollout
from vidyagym.runtime import VidyaEnv
from vidyagym.schemas import CheckResult

log = logging.getLogger("vidyagym.qualify")

RECORDERS = ("vidyagym session", "vidyagym play")


@dataclass(frozen=True)
class ValidityConfig:
    episodes: int = 5
    """Random-play episodes."""
    noop_steps: int = 60
    """Length of the do-nothing episode."""
    episode_steps: int = 1000
    """Episode cap for tasks without max_steps."""
    min_dense: float = 0.1
    """Minimum share of random-play steps whose reward differs from the usual per-step value."""
    max_trivial: float = 0.5
    """Maximum random-play success rate."""
    max_waiting: float = 0.5
    """Maximum share of the agent's recorded steps that are the do-nothing action."""
    seed: int = 1000


def replay(env: VidyaEnv, record: dict[str, Any]) -> Episode:
    """Re-run a recording's actions from its seed (for deterministic games)."""

    from vidyagym.bridge.codec import from_wire

    actions = iter(from_wire(a, env.action_space, "action") for a in record["actions"])
    return Rollout(env).run(
        lambda: next(actions),
        label="replay",
        seed=int(record["seed"]),
        cap=len(record["actions"]),
    )


@dataclass
class _Evidence:
    noop: Episode | None
    random: list[Episode]
    runs: list[dict[str, Any]]
    replayed: list[Episode | None]
    steps_per_s: float
    noop_action: Any = None
    verified: list[Any] = field(default_factory=list)
    """`trace verify` of each run's recorded trace (None for runs with a problem)."""


def _collect(
    env: VidyaEnv, config: ValidityConfig, runs: Sequence[dict[str, Any]]
) -> _Evidence:
    from vidyagym.package.verify import verify_trace

    core = env.unwrapped
    task = deepcopy(core.task)
    verified = [
        verify_trace(
            record["trace"],
            name=record.get("file"),
            task=lambda: deepcopy(task),
            observation_space=core.adapter.observation_space,
        )
        if "problem" not in record and record.get("trace")
        else None
        for record in runs
    ]
    cap = core.task.max_steps or config.episode_steps
    began = time.monotonic()
    rollout = Rollout(env)
    random_policy = None
    if callable(getattr(core.task, "legal_actions", None)):
        from vidyagym.policies import legal_policy

        legal = legal_policy(env, seed=config.seed)
        random_policy = lambda: legal(rollout.observation)  # noqa: E731
    random_runs = [
        rollout.run(random_policy, seed=config.seed + i, cap=cap) for i in range(config.episodes)
    ]
    rate = sum(len(r.rewards) for r in random_runs) / max(
        time.monotonic() - began, 1e-6
    )
    log.info(
        "random play: %d episodes, returns %s, %.0f steps/s",
        len(random_runs),
        [round(r.ret, 3) for r in random_runs],
        rate,
    )
    noop = None
    if core.noop_action is not None:
        action = core.noop_action
        noop = rollout.run(
            lambda: action,
            label="noop",
            seed=config.seed + 100,
            cap=min(config.noop_steps, cap),
        )
    deterministic = core.capabilities.deterministic
    replayed = [
        replay(env, record) if deterministic and "problem" not in record else None
        for record in runs
    ]
    from vidyagym.bridge.codec import to_wire

    noop_action = to_wire(core.noop_action) if core.noop_action is not None else None
    return _Evidence(noop, random_runs, list(runs), replayed, rate, noop_action, verified)


class TaskValidity(CheckSuite):
    """Do-nothing and random play, replays of agent runs when deterministic, then the checks.

    The rollouts run once, when the first check needs them (never if an earlier stage of the
    checklist failed).
    """

    log = log

    def __init__(
        self,
        factory: Callable[[], VidyaEnv],
        config: ValidityConfig | None = None,
        runs: Sequence[dict[str, Any]] = (),
    ):
        self.factory = factory
        self.config = config or ValidityConfig()
        self.runs = runs
        self._evidence: _Evidence | Exception | None = None

    @property
    def evidence(self) -> _Evidence:
        if self._evidence is None:
            env = self.factory()
            try:
                self._evidence = _collect(env, self.config, self.runs)
            except Exception as exc:
                self._evidence = exc
                raise Fail(f"validity rollouts failed: {type(exc).__name__}: {exc}") from exc
            finally:
                env.close()
        if isinstance(self._evidence, Exception):
            raise Skip("validity rollouts failed")
        return self._evidence

    @check("validity")
    def do_nothing(self) -> dict:
        ev = self.evidence
        run = ev.noop
        if run is None:
            raise Skip(
                "plugin declares no noop_action; pass noop_action= to the plugin"
            )
        if run.success:
            raise Fail(f"doing nothing succeeded: {run.reason}")
        if run.ret > 1e-9:
            raise Fail(
                f"doing nothing earned {run.ret:.4g} in {len(run.rewards)} steps"
            )
        return {"noop_return": run.ret}

    @check("validity")
    def random_signal(self) -> dict:
        ev = self.evidence
        rewards = [r for run in ev.random for r in run.rewards]
        for run in ev.random:
            if not all(math.isfinite(v) for v in run.rewards + run.progress):
                raise Fail(f"non-finite reward or progress (seed {run.seed})")
            if run.error:
                raise Fail(f"episode errored (seed {run.seed}): {run.error}")
            if not run.complete:
                raise Fail(
                    f"episode did not end within {len(run.rewards)} steps (seed {run.seed}); "
                    "set max_steps"
                )
        if len(set(rewards)) < 2:
            raise Fail(f"reward is constant ({rewards[0]:.4g}) under random play")
        return {
            "random_mean_return": float(np.mean([r.ret for r in ev.random])),
            "steps_per_s": ev.steps_per_s,
        }

    @check("validity")
    def dense_reward(self) -> dict:
        ev = self.evidence
        rewards = [r for run in ev.random for r in run.rewards]
        # A constant per-step cost is not signal: count steps that differ from the usual reward.
        values, counts = np.unique(rewards, return_counts=True)
        idle = float(values[counts.argmax()])
        share = float(np.mean([not math.isclose(r, idle) for r in rewards]))
        if share < self.config.min_dense:
            raise Fail(
                f"only {share:.1%} of random-play steps earn anything beyond the usual "
                f"{idle:.4g} (need {self.config.min_dense:.0%}). Pay for progress every step: "
                "measure a continuous quantity (distance to the goal), not milestones"
            )
        return {"nonzero_share": share}

    @check("validity")
    def not_trivial(self) -> dict:
        ev = self.evidence
        rate = float(np.mean([r.success for r in ev.random]))
        if rate > self.config.max_trivial:
            raise Fail(
                f"random play succeeds {rate:.0%} of the time (max {self.config.max_trivial:.0%}); "
                "the task is too easy"
            )
        return {"random_success_rate": rate}

    @check("validity")
    def agent_runs(self) -> dict:
        ev = self.evidence
        if not ev.runs:
            raise Fail(
                "no recorded agent runs; play the task with `vidyagym session start` "
                "(up to 3 seeds) so evidence/runs/ shows it can be won"
            )
        wins, losses = [], []
        for record, again, verified in zip(ev.runs, ev.replayed, ev.verified or [None] * len(ev.runs)):
            if "problem" in record:
                raise Fail(
                    f"recording {record['file']} {record['problem']}; every attempt in "
                    "evidence/runs/index.jsonl counts, so keep its file as recorded"
                )
            name = record.get("file") or f"seed {record['seed']}"
            if not str(record.get("recorded_by", "")).startswith(RECORDERS):
                raise Fail(
                    f"{name}: not recorded by `vidyagym session` or `vidyagym play`"
                )
            if verified is None:
                raise Fail(
                    f"{name}: recorded without a timed trace (older VidyaGym); record the run "
                    "again with `vidyagym session`"
                )
            if not verified.passed:
                broken = verified.failed()[0]
                raise Fail(f"{name}: trace verify failed {broken.name}: {broken.detail}")
            ret = float(sum(record["rewards"]))
            if again is not None and (
                again.success != bool(record["success"])
                or not math.isclose(again.ret, ret)
            ):
                raise Fail(
                    f"{name}: replaying the recording gave success={again.success} return "
                    f"{again.ret:.4g}, but it recorded success={record['success']} return "
                    f"{ret:.4g}; the game is not deterministic as claimed, or the file changed"
                )
            (wins if record["success"] else losses).append(ret)
        if not wins:
            raise Fail(
                f"none of {len(ev.runs)} recorded runs succeeded; play again on another "
                "seed, or fix the task if it can't be won"
            )
        played = ev.random + ([ev.noop] if ev.noop else [])
        losses += [e.ret for e in played if not e.success]
        if losses and min(wins) <= max(losses):
            raise Fail(
                f"a successful run earned {min(wins):.4g}, but an episode that didn't succeed "
                f"earned {max(losses):.4g}; success must out-earn every failure"
            )
        return {
            "runs": float(len(ev.runs)),
            "wins": float(len(wins)),
            "min_win": min(wins),
        }

    @check("validity")
    def decisions_matter(self) -> dict:
        ev = self.evidence
        if ev.noop_action is None:
            raise Skip("the plugin declares no noop_action")
        actions = [a for r in ev.runs if "problem" not in r for a in r["actions"]]
        if not actions:
            raise Skip("no recorded agent runs")
        waiting = sum(a == ev.noop_action for a in actions) / len(actions)
        if waiting > self.config.max_waiting:
            raise Fail(
                f"{waiting:.0%} of the agent's recorded steps were the do-nothing action, "
                "spent waiting for the game; set `timing: {until: ready}` in vidyagym.yaml so "
                "one step lasts until the game accepts input again, one step per decision"
            )
        return {"waiting": waiting}


def validity_checks(
    factory: Callable[[], VidyaEnv],
    config: ValidityConfig | None = None,
    runs: Sequence[dict[str, Any]] = (),
    *,
    checklist: Checklist | None = None,
) -> list[CheckResult]:
    """Run `TaskValidity` into `checklist` (or a new one); returns the checks it added."""

    checklist = checklist or Checklist(log)
    before = len(checklist.checks)
    TaskValidity(factory, config, runs).run_on(checklist)
    return checklist.checks[before:]
