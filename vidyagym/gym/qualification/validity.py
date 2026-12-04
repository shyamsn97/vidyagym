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

from vidyagym.checks import Checklist, CheckSpec, CheckSuite, Fail, Skip, Warn, check
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.rollout import Episode, Rollout
from vidyagym.schemas import CheckResult, CheckTier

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
    require_solvable: bool = False
    """When True, `agent_runs` failures (missing/unwon runs) fail qualification instead of warning."""
    fail_fast_unsolved: bool = False
    """When True alongside `require_solvable`, skip random play if zero valid winning runs exist."""
    max_random_seconds: float | None = 90.0
    """Wall-clock budget for random play on slow real-time (`until: period`) envs (>20s/episode)."""
    min_episodes: int = 2
    """Minimum complete random episodes to run even when `max_random_seconds` is reached."""
    seed: int = 1000


def replay(env: VidyaEnv, record: dict[str, Any]) -> Episode:
    """Re-run a recording's actions from its seed (for deterministic games)."""

    from vidyagym.gym.codec import from_wire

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
    teacher: list[Episode] = field(default_factory=list)
    teacher_error: str | None = None


def _try_load_package_teacher(env: VidyaEnv) -> tuple[Callable[..., Any] | None, str | None]:
    """Best-effort discovery of `<pkg>.teacher` for the environment's plugin package."""
    core = env.unwrapped
    plugin_mod = getattr(type(getattr(core, "task", None)), "__module__", "")
    if not plugin_mod or "." not in plugin_mod:
        return None, None
    pkg_root = plugin_mod.rsplit(".", 1)[0]
    teacher_mod_name = f"{pkg_root}.teacher"
    import importlib

    try:
        importlib.import_module(teacher_mod_name)
    except ModuleNotFoundError:
        return None, None
    except Exception as exc:
        return None, f"failed importing {teacher_mod_name}: {type(exc).__name__}: {exc}"

    try:
        from vidyagym.train.bc import load_teacher

        return load_teacher(teacher_mod_name, getattr(core, "id", ""), env), None
    except Exception as exc:
        return None, f"failed loading {teacher_mod_name}: {type(exc).__name__}: {exc}"


def _run_teacher_episodes(
    env: VidyaEnv,
    teacher_fn: Callable[..., Any],
    *,
    episodes: int,
    seed: int,
    cap: int,
) -> list[Episode]:
    """Run `teacher_fn` directly on `env` (encoding continuous actions via action_map if needed)."""
    from collections.abc import Mapping

    amap = getattr(env, "action_map", None)
    results: list[Episode] = []
    for i in range(max(1, episodes)):
        ep_seed = seed + i
        obs, info = env.reset(seed=ep_seed)
        if hasattr(teacher_fn, "reset"):
            try:
                teacher_fn.reset()  # type: ignore[attr-defined]
            except TypeError:
                teacher_fn.reset(info)  # type: ignore[attr-defined]
        rewards: list[float] = []
        progress: list[float] = []
        term_totals: dict[str, float] = {}
        term_hits: dict[str, int] = {}
        ep_terminated = False
        ep_truncated = False
        success = False
        err: str | None = None
        try:
            for _ in range(cap):
                raw_act = teacher_fn(obs, info if isinstance(info, Mapping) else {}, env.unwrapped)
                act = raw_act
                if (
                    isinstance(raw_act, Mapping)
                    and amap is not None
                    and hasattr(amap, "encode")
                    and any(isinstance(v, (float, np.floating)) for v in raw_act.values())
                ):
                    try:
                        act = amap.encode(raw_act)
                    except Exception:
                        act = raw_act
                obs, reward, terminated, truncated, info = env.step(act)
                rewards.append(float(reward))
                if isinstance(info, Mapping):
                    if "progress" in info:
                        progress.append(float(info["progress"]))
                    if info.get("success"):
                        success = True
                    for k, v in (info.get("reward_terms") or {}).items():
                        fv = float(v)
                        term_totals[k] = term_totals.get(k, 0.0) + fv
                        if fv != 0.0:
                            term_hits[k] = term_hits.get(k, 0) + 1
                if terminated or truncated:
                    ep_terminated = bool(terminated)
                    ep_truncated = bool(truncated)
                    break
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        results.append(
            Episode(
                seed=ep_seed,
                policy="teacher",
                rewards=rewards,
                progress=progress,
                terminated=ep_terminated,
                truncated=ep_truncated,
                success=success,
                error=err,
                reward_term_totals=term_totals,
                reward_term_hits=term_hits,
            )
        )
    return results


def _has_candidate_win(runs: Sequence[dict[str, Any]], verified: Sequence[Any]) -> bool:
    for record, check_report in zip(runs, verified):
        if "problem" in record:
            continue
        if not str(record.get("recorded_by", "")).startswith(RECORDERS):
            continue
        if check_report is None or not check_report.passed:
            continue
        if record.get("success") or record.get("older_code"):
            return True
    return False


def _collect(
    env: VidyaEnv,
    config: ValidityConfig,
    runs: Sequence[dict[str, Any]],
    *,
    precomputed_noop: Episode | None = None,
) -> _Evidence:
    from vidyagym.gym.codec import to_wire
    from vidyagym.gym.traces.verify import verify_trace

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
    noop_raw = getattr(env, "noop_action", core.noop_action)
    noop_wire = to_wire(noop_raw) if noop_raw is not None else None
    if (
        config.require_solvable
        and config.fail_fast_unsolved
        and not _has_candidate_win(runs, verified)
    ):
        return _Evidence(None, [], list(runs), [None] * len(runs), 0.0, noop_wire, verified)

    cap = core.task.max_steps or config.episode_steps
    rollout = Rollout(env)
    noop = None
    if noop_raw is not None:
        want_noop = min(config.noop_steps, cap)
        if precomputed_noop is not None and (
            precomputed_noop.done or len(precomputed_noop.rewards) >= want_noop
        ):
            noop = precomputed_noop
        else:
            noop = rollout.run(
                lambda: noop_raw,
                label="noop",
                seed=config.seed + 100,
                cap=want_noop,
            )

    timing = getattr(core, "timing_config", None)
    is_slow_realtime = (
        timing is not None
        and getattr(timing, "until", None) == "period"
        and getattr(timing, "step_hz", 0) > 0
        and (cap / float(timing.step_hz)) > 20.0
    )
    began = time.monotonic()
    random_runs: list[Episode] = []
    for i in range(config.episodes):
        if (
            is_slow_realtime
            and config.max_random_seconds is not None
            and len(random_runs) >= config.min_episodes
            and (time.monotonic() - began) >= config.max_random_seconds
        ):
            log.info(
                "random play reached wall-clock budget (%.1fs >= %.1fs) after %d/%d episodes",
                time.monotonic() - began,
                config.max_random_seconds,
                len(random_runs),
                config.episodes,
            )
            break
        random_runs.append(rollout.run(seed=config.seed + i, cap=cap))
    rate = sum(len(r.rewards) for r in random_runs) / max(
        time.monotonic() - began, 1e-6
    )
    log.info(
        "random play: %d episodes, returns %s, %.0f steps/s",
        len(random_runs),
        [round(r.ret, 3) for r in random_runs],
        rate,
    )
    teacher_fn, teacher_err = _try_load_package_teacher(env)
    teacher_runs: list[Episode] = []
    if teacher_fn is not None:
        t_eps = 2 if is_slow_realtime else min(3, max(1, config.episodes))
        teacher_runs = _run_teacher_episodes(
            env, teacher_fn, episodes=t_eps, seed=config.seed + 500, cap=cap
        )
        log.info(
            "teacher play: %d episodes, returns %s",
            len(teacher_runs),
            [round(r.ret, 3) for r in teacher_runs],
        )

    deterministic = core.capabilities.deterministic
    replayed = [
        replay(env, record) if deterministic and "problem" not in record else None
        for record in runs
    ]
    return _Evidence(
        noop,
        random_runs,
        list(runs),
        replayed,
        rate,
        noop_wire,
        verified,
        teacher=teacher_runs,
        teacher_error=teacher_err,
    )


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
        *,
        precomputed_noop: Callable[[], Episode | None] | None = None,
    ):
        self.factory = factory
        self.config = config or ValidityConfig()
        self.runs = runs
        self._precomputed_noop = precomputed_noop
        self._evidence: _Evidence | Exception | None = None

    def check_tier(self, spec: CheckSpec) -> CheckTier | None:
        if spec.name == "agent_runs" and self.config.require_solvable:
            return CheckTier.REQUIRED
        return spec.tier

    @property
    def evidence(self) -> _Evidence:
        if self._evidence is None:
            env = self.factory()
            try:
                pre_noop = self._precomputed_noop() if self._precomputed_noop is not None else None
                self._evidence = _collect(
                    env, self.config, self.runs, precomputed_noop=pre_noop
                )
            except Exception as exc:
                self._evidence = exc
                raise Fail(f"validity rollouts failed: {type(exc).__name__}: {exc}") from exc
            finally:
                env.close()
        if isinstance(self._evidence, Exception):
            raise Skip("validity rollouts failed")
        return self._evidence

    def measurements(self) -> dict[str, Any]:
        if not isinstance(self._evidence, _Evidence):
            return {}
        ev = self._evidence
        out: dict[str, Any] = {}
        if ev.noop is not None:
            out["do_nothing_return"] = round(ev.noop.ret, 4)
        wins = sum(1 for r in ev.random if r.success)
        out["random_wins"] = f"{wins}/{len(ev.random)}"
        if ev.random:
            out["random_mean_return"] = round(float(np.mean([r.ret for r in ev.random])), 4)
            term_hits: dict[str, int] = {}
            positive_steps = 0
            for run in ev.random:
                positive_steps += sum(1 for r in run.rewards if r > 0.0)
                for term, count in run.reward_term_hits.items():
                    term_hits[term] = term_hits.get(term, 0) + count
            out["positive_reward_steps"] = positive_steps
            if term_hits:
                out["reward_term_hits"] = dict(sorted(term_hits.items()))
        valid_returns = [
            float(sum(r["rewards"]))
            for r in ev.runs
            if "problem" not in r and isinstance(r.get("rewards"), list)
        ]
        if valid_returns:
            out["agent_best_return"] = round(max(valid_returns), 4)
        out["steps_per_s"] = round(ev.steps_per_s, 1)
        return out

    @check("validity", tier=CheckTier.REQUIRED)
    def random_signal(self) -> dict:
        ev = self.evidence
        if not ev.random:
            raise Skip("random play skipped (require_solvable has no verified winning runs)")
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
        random_mean = float(np.mean([r.ret for r in ev.random]))

        # When a package provides `teacher.py`, verify solvability directly: teacher > random & > 0.
        if ev.teacher_error:
            raise Fail(f"package teacher.py failed to load: {ev.teacher_error}")
        if ev.teacher:
            for run in ev.teacher:
                if not all(math.isfinite(v) for v in run.rewards + run.progress):
                    raise Fail(f"teacher episode produced non-finite reward (seed {run.seed})")
                if run.error:
                    raise Fail(f"teacher episode errored (seed {run.seed}): {run.error}")
            teacher_mean = float(np.mean([r.ret for r in ev.teacher]))
            if teacher_mean <= 0.0 or teacher_mean <= random_mean:
                raise Fail(
                    f"teacher did not beat random with positive reward "
                    f"(teacher_mean={teacher_mean:.4g}, random_mean={random_mean:.4g})"
                )
            return {
                "random_mean_return": random_mean,
                "teacher_mean_return": teacher_mean,
                "steps_per_s": ev.steps_per_s,
            }

        if len(set(rewards)) < 2:
            raise Fail(f"reward is constant ({rewards[0]:.4g}) under random play")
        has_positive_random = any(r > 0.0 for r in rewards) or any(
            v > 0.0 for run in ev.random for v in run.reward_term_totals.values()
        )
        has_positive_agent = any(
            "problem" not in rec
            and (
                bool(rec.get("success"))
                or any(float(r) > 0.0 for r in (rec.get("rewards") or ()))
            )
            for rec in ev.runs
        )
        if not has_positive_random and not has_positive_agent:
            fired = sorted(
                {term for run in ev.random for term, n in run.reward_term_hits.items() if n > 0}
            )
            detail = (
                f"no positive reward occurred across random play or recorded runs "
                f"(max step reward {max(rewards):.4g}; non-zero terms: {fired or ['none']}); "
                "add a scripted teacher (`src/<pkg>/teacher.py`) or verify positive task events fire"
            )
            raise Fail(detail)
        return {
            "random_mean_return": random_mean,
            "steps_per_s": ev.steps_per_s,
        }

    @check("validity", tier=CheckTier.ADVISORY)
    def dense_reward(self) -> dict:
        ev = self.evidence
        if not ev.random:
            raise Skip("random play skipped (require_solvable has no verified winning runs)")
        rewards = [r for run in ev.random for r in run.rewards]
        # A constant per-step cost is not signal: count steps that differ from the usual reward.
        values, counts = np.unique(rewards, return_counts=True)
        idle = float(values[counts.argmax()])
        share = float(np.mean([not math.isclose(r, idle) for r in rewards]))
        positive_share = float(np.mean([r > 0.0 for r in rewards]))
        if positive_share == 0.0:
            raise Warn(
                "0.0% of random-play steps earned a positive reward (all variation came from "
                "penalties/costs); verify positive shaping terms actually fire"
            )
        if share < self.config.min_dense:
            raise Warn(
                f"only {share:.1%} of random-play steps earn anything beyond the usual "
                f"{idle:.4g} (aim for {self.config.min_dense:.0%}). Dense rewards train more "
                "easily: pay for progress every step when possible"
            )
        return {"nonzero_share": share, "positive_share": positive_share}

    @check("validity", tier=CheckTier.ADVISORY)
    def agent_runs(self) -> dict:
        ev = self.evidence
        verdict_err = Fail if self.config.require_solvable else Warn
        if not ev.runs:
            raise verdict_err(
                "solvability not verified (run `vidyagym play <env> --policy <baseline.py:fn>` "
                "or `--policy jev` to record a win)"
            )
        wins, losses = [], []
        older_only = False
        for record, again, verified in zip(
            ev.runs, ev.replayed, ev.verified or [None] * len(ev.runs)
        ):
            if "problem" in record:
                raise verdict_err(
                    f"recording {record['file']} {record['problem']}; every attempt in "
                    "evidence/runs/index.jsonl counts, so keep its file as recorded"
                )
            name = record.get("file") or f"seed {record['seed']}"
            if not str(record.get("recorded_by", "")).startswith(RECORDERS):
                raise verdict_err(
                    f"{name}: not recorded by `vidyagym session` or `vidyagym play`"
                )
            if verified is None:
                if record.get("older_code"):
                    older_only = True
                    continue
                raise verdict_err(
                    f"{name}: recorded without a timed trace (older VidyaGym); record again "
                    "with `vidyagym play`"
                )
            if record.get("older_code"):
                if verified.passed and again is not None and again.success:
                    wins.append(again.ret)
                    continue
                older_only = True
                continue
            if not verified.passed:
                broken = verified.failed()[0]
                raise verdict_err(f"{name}: trace verify failed {broken.name}: {broken.detail}")
            ret = float(sum(record["rewards"]))
            if again is not None and (
                again.success != bool(record["success"])
                or not math.isclose(again.ret, ret)
            ):
                raise verdict_err(
                    f"{name}: replaying the recording gave success={again.success} return "
                    f"{again.ret:.4g}, but it recorded success={record['success']} return "
                    f"{ret:.4g}; the game is not deterministic as claimed, or the file changed"
                )
            (wins if record["success"] else losses).append(ret)
        if not wins:
            if older_only:
                raise verdict_err(
                    "recorded on older code and could not be deterministically replayed; "
                    "re-record with `vidyagym play --plan <recording>`"
                )
            raise verdict_err(
                f"none of {len(ev.runs)} recorded runs succeeded; solvability not verified"
            )
        played = ev.random + ([ev.noop] if ev.noop else [])
        losses += [e.ret for e in played if not e.success]
        if losses and min(wins) <= max(losses):
            raise verdict_err(
                f"a successful run earned {min(wins):.4g}, but an episode that didn't succeed "
                f"earned {max(losses):.4g}; success should out-earn every failure"
            )
        random_mean = float(np.mean([r.ret for r in ev.random])) if ev.random else None
        if random_mean is not None and float(np.mean(wins)) <= random_mean:
            raise verdict_err(
                f"winning agent runs averaged {float(np.mean(wins)):.4g}, not above random play "
                f"({random_mean:.4g}); reward signal does not separate skill from random"
            )
        return {
            "runs": float(len(ev.runs)),
            "wins": float(len(wins)),
            "min_win": min(wins),
        }

    @check("validity", tier=CheckTier.ADVISORY)
    def decisions_matter(self) -> dict:
        ev = self.evidence
        if ev.noop_action is None:
            raise Skip("the plugin declares no noop_action")
        actions = [a for r in ev.runs if "problem" not in r for a in r["actions"]]
        if not actions:
            raise Skip("no recorded agent runs")
        waiting = sum(a == ev.noop_action for a in actions) / len(actions)
        if waiting > self.config.max_waiting:
            raise Warn(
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
