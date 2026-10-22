"""Task-validity checks: show a task is valid and solvable without anyone solving it.

Every check runs core policies against the live environment: do-nothing, random play, and a
generic search when the game can snapshot or replay. Tasks only provide `progress`, `success`,
and the `start` reset option; see docs/TASK_VALIDATION.md.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vidyagym.runtime import VidyaEnv
from vidyagym.schemas import QualificationCheck, QualificationStatus

log = logging.getLogger("vidyagym.qualify")

VALIDITY_CHECKS = (
    "progress_reported",
    "do_nothing",
    "random_signal",
    "progress_truth",
    "dense_reward",
    "policy_ranking",
    "success_beats_failure",
    "not_trivial",
    "stretches_witnessed",
)


@dataclass(frozen=True)
class ValidityConfig:
    episodes: int = 10
    """Random episodes from the real start."""
    noop_episodes: int = 3
    stretches: int = 5
    """The task is split into this many stretches by start point."""
    stretch_episodes: int = 10
    """Random-witness episodes per stretch (stops early once the stretch is crossed)."""
    stretch_steps: int | None = None
    """Step cap per stretch episode; defaults to the task's max_steps."""
    search_steps: int = 3000
    """Search budget per stretch, in environment steps."""
    episode_steps: int = 1000
    """Episode cap for tasks without max_steps."""
    min_dense: float = 0.1
    """Minimum share of random-play steps with a non-zero reward."""
    max_trivial: float = 0.5
    """Maximum random success rate from the real start."""
    min_rank: float = 0.5
    """Minimum rank correlation between final progress and return."""
    progress_tolerance: float = 0.02
    repeats: int = 2
    seed: int = 1000
    time_budget_s: float | None = 360.0
    """Wall-clock budget for all repeats; search budgets shrink to fit the measured step rate."""


@dataclass
class Episode:
    policy: str
    start: float
    seed: int
    rewards: list[float] = field(default_factory=list)
    progress: list[float] = field(default_factory=list)
    success: bool = False
    terminated: bool = False
    truncated: bool = False
    reason: str | None = None
    error: str | None = None

    @property
    def ret(self) -> float:
        return float(sum(self.rewards))

    @property
    def complete(self) -> bool:
        """Ended by termination or the time limit (not a step cap or an error)."""

        return self.error is None and (self.terminated or self.truncated)

    @property
    def final_progress(self) -> float:
        return self.progress[-1] if self.progress else self.start

    @property
    def max_progress(self) -> float:
        return max(self.progress, default=self.start)


class MissingProgress(Exception):
    pass


def _reset(env: VidyaEnv, seed: int, start: float) -> None:
    env.reset(seed=seed, options={"start": start} if start else None)


def rollout(
    env: VidyaEnv,
    policy: Callable[[], Any],
    *,
    label: str,
    seed: int,
    start: float = 0.0,
    cap: int,
    first: Any = None,
) -> Episode:
    episode = Episode(label, start, seed)
    env.action_space.seed(seed)
    _reset(env, seed, start)
    for index in range(cap):
        action = first if (index == 0 and first is not None) else policy()
        _, reward, terminated, truncated, info = env.step(action)
        episode.rewards.append(float(reward))
        progress = info.get("progress")
        if progress is None:
            raise MissingProgress()
        episode.progress.append(float(progress))
        if terminated or truncated:
            episode.terminated, episode.truncated = terminated, truncated
            episode.success = bool(terminated and info.get("success"))
            episode.reason = info.get("terminal_reason") or info.get(
                "truncation_reason"
            )
            if truncated and info.get("truncation_reason") != "time_limit":
                episode.error = str(info.get("error", episode.reason))
            break
    return episode


def _replayed(env: VidyaEnv, record: dict[str, Any]) -> dict[str, Any]:
    """Re-run a recorded witness on a deterministic game; its own numbers are not trusted."""

    from vidyagym.bridge.codec import from_wire

    actions = iter(from_wire(a, env.action_space, "action") for a in record["actions"])
    run = rollout(
        env,
        lambda: next(actions),
        label="recorded",
        seed=int(record["seed"]),
        start=float(record["start"]),
        cap=len(record["actions"]),
    )
    return {**record, "progress": run.progress, "success": run.success}


@dataclass
class _Cell:
    progress: float
    ret: float
    actions: list[Any]
    token: Any = None
    visits: int = 0


@dataclass
class Found:
    start: float
    progress: float
    success: bool
    ret: float
    steps: int
    actions: list[Any]


def search(
    env: VidyaEnv,
    *,
    seed: int,
    start: float,
    target: float,
    budget: int,
    buckets: int = 50,
    chunk: int = 8,
) -> Found:
    """Go-Explore-style search over progress buckets using snapshots or deterministic replay.

    Repeatedly returns to a rarely-visited cell (one per progress bucket) and explores with
    random actions; stops at success, at `target` progress, or when the step budget is spent.
    """

    snapshots = env.can_snapshot
    rng = random.Random(seed)
    env.action_space.seed(seed)
    _reset(env, seed, start)
    root = _Cell(start, 0.0, [], env.snapshot() if snapshots else None)
    archive: dict[int, _Cell] = {-1: root}
    best = root
    steps = 0
    while steps < budget:
        cells = list(archive.values())
        cell = rng.choices(cells, [1 / math.sqrt(c.visits + 1) for c in cells])[0]
        cell.visits += 1
        if snapshots:
            env.restore(cell.token)
        else:
            _reset(env, seed, start)
            for action in cell.actions:
                env.step(action)
            steps += len(cell.actions)
        actions, ret = list(cell.actions), cell.ret
        for _ in range(chunk):
            action = env.action_space.sample()
            _, reward, terminated, truncated, info = env.step(action)
            steps += 1
            actions.append(deepcopy(action))
            ret += float(reward)
            progress = float(info.get("progress", 0.0))
            if terminated or truncated:
                if terminated and info.get("success"):
                    return Found(start, 1.0, True, ret, steps, actions)
                break
            bucket = int(progress * buckets)
            known = archive.get(bucket)
            if known is None or (progress, ret) > (known.progress, known.ret):
                archive[bucket] = _Cell(
                    progress, ret, list(actions), env.snapshot() if snapshots else None
                )
                if progress > best.progress:
                    best = archive[bucket]
            if progress >= target:
                return Found(start, progress, False, ret, steps, actions)
    return Found(start, best.progress, False, best.ret, steps, best.actions)


def _ranks(values: Sequence[float]) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    order = data.argsort(kind="mergesort")
    ranks = np.empty(len(data))
    i = 0
    while i < len(data):
        j = i
        while j + 1 < len(data) and data[order[j + 1]] == data[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Rank correlation, or None when either side is constant."""

    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


class _Fail(Exception):
    pass


class _Skip(Exception):
    pass


@dataclass
class _Evidence:
    starts: list[float]
    start_progress: list[float]
    noop: list[Episode]
    random: list[Episode]
    stretch: list[Episode]
    found: list[Found]
    witness: str
    recorded: list[dict[str, Any]]
    covered: list[str | None]
    targets: list[float]
    steps_per_s: float = 0.0
    budget_cut: bool = False


def _collect(
    env: VidyaEnv,
    config: ValidityConfig,
    seed: int,
    witnesses: Sequence[dict[str, Any]],
) -> _Evidence:
    cap = env.task.max_steps or config.episode_steps
    stretch_cap = config.stretch_steps or cap
    noop = env.noop_action
    sample = env.action_space.sample
    began = time.monotonic()
    deadline = (
        began + config.time_budget_s / config.repeats if config.time_budget_s else None
    )
    cut = False

    def steps_done() -> int:
        runs = random_runs + noop_runs + stretch_runs
        return sum(len(r.progress) for r in runs) + sum(f.steps for f in found)

    def steps_per_s() -> float:
        return steps_done() / max(time.monotonic() - began, 1e-6)

    def search_budget(full: int, searches_left: int) -> int:
        nonlocal cut
        if deadline is None:
            return full
        left = max(deadline - time.monotonic(), 0.0)
        fitted = int(steps_per_s() * left / max(searches_left, 1))
        if fitted < full:
            cut = True
        return max(min(full, fitted), 1)

    random_runs: list[Episode] = []
    noop_runs: list[Episode] = []
    stretch_runs: list[Episode] = []
    found: list[Found] = []
    for i in range(config.episodes):
        random_runs.append(rollout(env, sample, label="random", seed=seed + i, cap=cap))
    log.info(
        "random play: %d episodes, %d steps, %.0f steps/s",
        len(random_runs),
        steps_done(),
        steps_per_s(),
    )
    if noop is not None:
        noop_runs = [
            rollout(env, lambda: noop, label="noop", seed=seed + 100 + i, cap=cap)
            for i in range(config.noop_episodes)
        ]

    n = config.stretches
    starts = [i / n for i in range(n)]
    start_progress = [0.0]
    for i, start in enumerate(starts[1:], 1):
        probe = rollout(
            env,
            sample,
            label="probe",
            seed=seed + 200 + i,
            start=start,
            cap=1,
            first=noop,
        )
        start_progress.append(probe.progress[0])
    targets = start_progress[1:] + [1.0]

    searchable = env.can_snapshot or env.capabilities.deterministic
    witness = "search" if searchable else "random"
    recorded = [
        _replayed(env, record) if env.capabilities.deterministic else record
        for record in witnesses
    ]

    def covered_by(i: int) -> str | None:
        # A witness that started at or before stretch i and got past its end crosses it.
        reach = starts[i] + 1e-9
        last = i == n - 1
        for run in random_runs + stretch_runs:
            if run.start <= reach and (
                run.success or (not last and run.max_progress >= targets[i])
            ):
                return run.policy
        for hit in found:
            if hit.start <= reach and (
                hit.success or (not last and hit.progress >= targets[i])
            ):
                return "search"
        for record in recorded:
            if record["start"] <= reach and (
                record["success"]
                or (not last and max(record["progress"], default=0) >= targets[i])
            ):
                return "recorded"
        return None

    def uncovered(first: int = 0) -> int:
        return sum(covered_by(i) is None for i in range(first, n))

    if searchable and uncovered():
        budget = search_budget(config.search_steps * n, 1 + uncovered())
        hit = search(env, seed=seed + 300, start=0.0, target=1.0, budget=budget)
        found.append(hit)
        log.info(
            "search from the start: progress %.2f in %d of %d steps",
            hit.progress,
            hit.steps,
            budget,
        )
    for i, start in enumerate(starts):
        if covered_by(i) is not None:
            continue
        if searchable:
            budget = search_budget(config.search_steps, uncovered(i))
            hit = search(
                env, seed=seed + 400 + i, start=start, target=targets[i], budget=budget
            )
            found.append(hit)
            log.info(
                "search from %.2f to %.2f: progress %.2f in %d of %d steps",
                start,
                targets[i],
                hit.progress,
                hit.steps,
                budget,
            )
            continue
        for k in range(config.stretch_episodes):
            stretch_runs.append(
                rollout(
                    env,
                    sample,
                    label="random",
                    seed=seed + 1000 * (i + 1) + k,
                    start=start,
                    cap=stretch_cap,
                    first=noop,
                )
            )
            if covered_by(i) is not None:
                break
    return _Evidence(
        starts,
        start_progress,
        noop_runs,
        random_runs,
        stretch_runs,
        found,
        witness,
        recorded,
        [covered_by(i) for i in range(n)],
        targets,
        steps_per_s(),
        cut,
    )


def _checks(ev: _Evidence, config: ValidityConfig) -> dict[str, Callable[[], dict]]:
    tol = config.progress_tolerance
    episodes = ev.noop + ev.random + ev.stretch

    def do_nothing() -> dict:
        if not ev.noop:
            raise _Skip(
                "plugin declares no noop_action; pass noop_action= to the plugin"
            )
        for run in ev.noop:
            if run.success:
                raise _Fail(f"doing nothing succeeded (seed {run.seed}): {run.reason}")
            if run.ret > 1e-9:
                raise _Fail(f"doing nothing earned {run.ret:.4g} (seed {run.seed})")
            if run.max_progress > tol:
                step = next(i for i, p in enumerate(run.progress) if p > tol)
                raise _Fail(
                    f"doing nothing raised progress to {run.max_progress:.3g} "
                    f"(seed {run.seed}, from step {step})"
                )
        return {"noop_return": max(r.ret for r in ev.noop)}

    def random_signal() -> dict:
        rewards = [r for run in ev.random for r in run.rewards]
        for run in ev.random:
            values = run.rewards + run.progress
            if not all(math.isfinite(v) for v in values):
                raise _Fail(f"non-finite reward or progress (seed {run.seed})")
            if not all(0.0 <= p <= 1.0 for p in run.progress):
                raise _Fail(f"progress outside [0, 1] (seed {run.seed})")
            if run.error:
                raise _Fail(f"episode errored (seed {run.seed}): {run.error}")
            if not run.complete:
                raise _Fail(
                    f"episode did not end within {len(run.rewards)} steps (seed {run.seed}); "
                    "set max_steps"
                )
        if len(set(rewards)) < 2:
            raise _Fail(f"reward is constant ({rewards[0]:.4g}) under random play")
        return {
            "random_success_rate": float(np.mean([r.success for r in ev.random])),
            "random_mean_return": float(np.mean([r.ret for r in ev.random])),
            "random_mean_final_progress": float(
                np.mean([r.final_progress for r in ev.random])
            ),
        }

    def progress_truth() -> dict:
        for run in episodes:
            if run.success and run.final_progress < 1.0 - 1e-6:
                raise _Fail(
                    f"{run.policy} episode succeeded at progress {run.final_progress:.3g} "
                    f"(start {run.start}, seed {run.seed}); success must mean progress 1"
                )
            if run.complete and not run.success and run.final_progress >= 1.0 - 1e-6:
                raise _Fail(
                    f"{run.policy} episode reached progress 1 without success "
                    f"(start {run.start}, seed {run.seed}, {run.reason})"
                )
        width = 1.0 / len(ev.starts)
        for start, actual in zip(ev.starts, ev.start_progress):
            if abs(actual - start) > width:
                raise _Fail(
                    f"start={start:.2f} begins at progress {actual:.3g}; the start option "
                    "must place the episode within one stretch of the requested point"
                )
        return {}

    def dense_reward() -> dict:
        rewards = [r for run in ev.random for r in run.rewards]
        # A constant per-step cost is not signal: count steps that differ from the usual reward.
        values, counts = np.unique(rewards, return_counts=True)
        idle = float(values[counts.argmax()])
        share = float(np.mean([not math.isclose(r, idle) for r in rewards]))
        moved = float(
            np.mean(
                [
                    not math.isclose(p, q)
                    for run in ev.random
                    for p, q in zip([run.start] + run.progress, run.progress)
                ]
            )
        )
        if share < config.min_dense:
            raise _Fail(
                f"only {share:.1%} of random-play steps earn anything beyond the usual "
                f"{idle:.4g} (need {config.min_dense:.0%}), and progress changes on "
                f"{moved:.1%} of steps. Measure progress from a continuous quantity "
                "(distance to the goal), not milestones, and pay its increase every step"
            )
        up, flat = [], []
        for run in ev.random + ev.stretch:
            # A started episode's true start progress is only known after its first step.
            previous = 0.0 if run.start == 0 else None
            for reward, progress in zip(run.rewards, run.progress):
                if previous is not None:
                    (up if progress > previous + 1e-9 else flat).append(reward)
                previous = progress
        if not up:
            raise _Fail(
                "random play never increased progress, so density is unmeasured"
            )
        if flat and np.mean(up) <= np.mean(flat):
            raise _Fail(
                f"steps that make progress earn {np.mean(up):.4g} on average, no more than "
                f"steps that don't ({np.mean(flat):.4g}); the reward doesn't follow progress"
            )
        metrics = {"nonzero_share": share, "progress_change_share": moved}
        full = [run for run in ev.random if run.complete]
        rank = spearman([r.final_progress for r in full], [r.ret for r in full])
        if rank is not None:
            metrics["progress_return_rank"] = rank
            if rank < config.min_rank:
                raise _Fail(
                    f"return tracks final progress poorly (rank correlation {rank:.2f}, "
                    f"need {config.min_rank}); episodes that get further must earn more"
                )
        return metrics

    def policy_ranking() -> dict:
        best_random = max(r.ret for r in ev.random)
        mean_random = float(np.mean([r.ret for r in ev.random]))
        from_start = [f for f in ev.found if f.start == 0.0]
        best = max([best_random] + [f.ret for f in from_start])
        compared = False
        if ev.noop:
            noop = max(r.ret for r in ev.noop)
            compared = True
            if best <= noop:
                raise _Fail(
                    f"no policy beat doing nothing (best {best:.4g}, do-nothing {noop:.4g})"
                )
        if from_start:
            compared = True
            if from_start[0].ret <= mean_random:
                raise _Fail(
                    f"search earned {from_start[0].ret:.4g}, no more than random play's "
                    f"average {mean_random:.4g}"
                )
        if not compared:
            raise _Skip("needs a noop_action or search to compare against random play")
        return {"best_return": best}

    def success_beats_failure() -> dict:
        groups: dict[float, list[Episode]] = {}
        for run in episodes:
            if run.complete:
                groups.setdefault(run.start, []).append(run)
        compared = 0
        for start, runs in sorted(groups.items()):
            wins = [r.ret for r in runs if r.success]
            losses = [r.ret for r in runs if not r.success]
            if wins and losses:
                compared += 1
                if min(wins) <= max(losses):
                    raise _Fail(
                        f"start={start:.2f}: a failed episode earned {max(losses):.4g}, "
                        f"a successful one only {min(wins):.4g}"
                    )
        if not compared:
            raise _Skip("no start had both successful and failed episodes")
        return {}

    def not_trivial() -> dict:
        rate = float(np.mean([r.success for r in ev.random]))
        if rate > config.max_trivial:
            raise _Fail(
                f"random play succeeds {rate:.0%} of the time from the real start "
                f"(max {config.max_trivial:.0%}); the task is too easy"
            )
        return {"random_success_rate": rate}

    def stretches_witnessed() -> dict:
        broken = [
            f"nothing crossed {ev.starts[i]:.2f} to "
            + ("success" if i == len(ev.starts) - 1 else f"{ev.targets[i]:.2f}")
            for i, how in enumerate(ev.covered)
            if how is None
        ]
        metrics = {
            "witnessed_share": sum(c is not None for c in ev.covered) / len(ev.covered),
            "search_steps": float(sum(f.steps for f in ev.found)),
            "steps_per_s": ev.steps_per_s,
        }
        if broken:
            advice = (
                "Implement snapshot/restore in the bridge so search runs (see "
                "build-game-bridge); random play can't cross run-ups or timed jumps. "
                if ev.witness == "random"
                else ""
            )
            if ev.budget_cut:
                advice += (
                    f"Search was cut short to fit the time budget at {ev.steps_per_s:.0f} "
                    "steps/s: make the bridge step faster (no real-time pacing) or raise "
                    "--time-budget. "
                )
            raise _Fail(
                f"{'; '.join(broken)} (witness: {ev.witness}). {advice}If it still fails, fix "
                "the course or task there, or record a witness with `vidyagym play`"
            )
        return metrics

    return {
        "do_nothing": do_nothing,
        "random_signal": random_signal,
        "progress_truth": progress_truth,
        "dense_reward": dense_reward,
        "policy_ranking": policy_ranking,
        "success_beats_failure": success_beats_failure,
        "not_trivial": not_trivial,
        "stretches_witnessed": stretches_witnessed,
    }


def _status(fn: Callable[[], dict]) -> QualificationCheck:
    name = fn.__name__
    try:
        metrics = fn()
    except _Skip as exc:
        return QualificationCheck(
            name=name, status=QualificationStatus.SKIPPED, detail=str(exc)
        )
    except _Fail as exc:
        return QualificationCheck(
            name=name, status=QualificationStatus.FAILED, detail=str(exc)
        )
    return QualificationCheck(
        name=name, status=QualificationStatus.PASSED, metrics=metrics
    )


def _once(
    factory: Callable[[], VidyaEnv],
    config: ValidityConfig,
    seed: int,
    witnesses: Sequence[dict[str, Any]],
) -> list[QualificationCheck]:
    env = factory()
    try:
        evidence = _collect(env, config, seed, witnesses)
    except MissingProgress:
        return [
            QualificationCheck(
                name="progress_reported",
                status=QualificationStatus.FAILED,
                detail="the task reports no progress; return TaskResult(progress=...) "
                "in [0, 1] from evaluate()",
            )
        ] + [_skipped(name, "progress is not reported") for name in VALIDITY_CHECKS[1:]]
    except Exception as exc:
        return [
            QualificationCheck(
                name="progress_reported",
                status=QualificationStatus.FAILED,
                detail=f"validity rollouts failed: {type(exc).__name__}: {exc}",
            )
        ] + [_skipped(name, "validity rollouts failed") for name in VALIDITY_CHECKS[1:]]
    finally:
        env.close()
    checks = [
        QualificationCheck(name="progress_reported", status=QualificationStatus.PASSED)
    ]
    return checks + [_status(fn) for fn in _checks(evidence, config).values()]


def _skipped(name: str, why: str) -> QualificationCheck:
    return QualificationCheck(name=name, status=QualificationStatus.SKIPPED, detail=why)


def validity_checks(
    factory: Callable[[], VidyaEnv],
    config: ValidityConfig | None = None,
    witnesses: Sequence[dict[str, Any]] = (),
) -> list[QualificationCheck]:
    """Run the validity checks `config.repeats` times with fresh seeds; all repeats must pass."""

    config = config or ValidityConfig()
    runs = []
    for r in range(config.repeats):
        log.info("task validity, repeat %d of %d", r + 1, config.repeats)
        runs.append(_once(factory, config, config.seed + 100_000 * r, witnesses))
    merged = []
    for checks in zip(*runs):
        first = checks[0]
        failed = next(
            (
                (r, c)
                for r, c in enumerate(checks)
                if c.status == QualificationStatus.FAILED
            ),
            None,
        )
        if failed is not None:
            r, check = failed
            prefix = f"repeat {r + 1}: " if config.repeats > 1 else ""
            merged.append(
                check.model_copy(update={"detail": prefix + (check.detail or "")})
            )
        else:
            merged.append(first)
    return merged
