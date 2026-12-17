"""Task-validity checks: doing nothing, random play, and recorded runs of an agent playing.

Doing nothing must earn nothing, random play must see a dense, varying reward without winning
too easily, and an agent's recorded runs (`vidyagym session`) must show the task can be won and
that winning out-earns everything else. See docs/TASK_VALIDATION.md.
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vidyagym.checks import Checklist, CheckSpec, CheckSuite, Fail, Skip, Warn, check
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.qualification.forensics import EpisodeRecorder
from vidyagym.gym.rollout import Episode, Rollout
from vidyagym.schemas import CheckResult, CheckTier

log = logging.getLogger("vidyagym.qualify")

RECORDERS = ("vidyagym session", "vidyagym play")
SOLVABILITY_SPEED_LADDER: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 32.0)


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
    require_timescale: bool = False
    """When True, require `capabilities.timescale=True` and teacher success at >= 2x speed."""
    fail_fast_unsolved: bool = False
    """When True alongside `require_solvable`, skip random play if zero valid winning runs exist."""
    max_random_seconds: float | None = 45.0
    """Wall-clock budget for random play on slow envs (both real-time and lockstep)."""
    min_episodes: int = 1
    """Minimum complete random episodes to run before honoring `max_random_seconds`."""
    max_teacher_attempts: int = 3
    """Maximum teacher solvability attempts across seeds (stops early on the first win)."""
    max_teacher_seconds: float | None = 480.0
    """Wall-clock budget across teacher solvability attempts."""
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
    claims_timescale: bool = False
    timescale_teacher: dict[str, Any] | None = None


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
    except ModuleNotFoundError as exc:
        if exc.name in (pkg_root, teacher_mod_name):
            return None, None
        return None, f"failed importing {teacher_mod_name}: {exc}"
    except Exception as exc:
        return None, f"failed importing {teacher_mod_name}: {type(exc).__name__}: {exc}"

    try:
        from vidyagym.gym.policies.loader import load_teacher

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
    recorder: EpisodeRecorder | None = None,
    options: dict[str, Any] | None = None,
    stop_on_win: bool = False,
    max_wall_s: float | None = None,
    policy_label: str = "teacher",
) -> list[Episode]:
    """Adapt the package teacher to the same rollout used for random play and replay."""
    amap = getattr(env, "action_map", None)
    agents = tuple(getattr(env.unwrapped, "agents", ("agent_0",)))

    def policy() -> Any:
        reset = getattr(teacher_fn, "reset", None)
        if rollout.episode.steps == 0 and callable(reset):
            try:
                inspect.signature(reset).bind()
            except TypeError:
                try:
                    reset(rollout.observation, rollout.info)
                except TypeError:
                    reset(rollout.info)
            else:
                reset()
        started = time.perf_counter() if recorder is not None and recorder.development else None
        act = teacher_fn(rollout.observation, rollout.info, env.unwrapped)
        if recorder is not None and started is not None:
            recorder.teacher_ms = (time.perf_counter() - started) * 1000
        if policy_label in ("noop", "random"):
            return act  # Already in the wrapped environment's action space.
        if (
            isinstance(act, Mapping)
            and hasattr(amap, "encode")
            and any(isinstance(v, (float, np.floating)) for v in act.values())
        ):
            act = amap.encode(act)
        if (
            len(agents) == 1
            and agents[0] in getattr(env.action_space, "spaces", {})
            and (not isinstance(act, Mapping) or agents[0] not in act)
        ):
            return {agents[0]: act}
        return act

    results: list[Episode] = []
    began = time.monotonic()
    for i in range(max(1, episodes)):
        if i > 0 and max_wall_s is not None and (time.monotonic() - began) >= max_wall_s:
            log.info(
                "teacher play reached wall-clock budget (%.1fs >= %.1fs) after %d/%d attempts",
                time.monotonic() - began,
                max_wall_s,
                len(results),
                episodes,
            )
            break
        ep_seed = seed + i
        if recorder is not None:
            recorder.attempt = i + 1
            recorder.agents = agents
            recorder.controls = tuple(getattr(env.unwrapped, "active_controls", ()) or ())
            recorder.fps = getattr(getattr(env.unwrapped, "timing_config", None), "step_hz", None) or 8
        rollout = Rollout(env, observer=recorder)
        try:
            episode = rollout.run(policy, seed=ep_seed, cap=cap, label=policy_label, options=options)
        except Exception as exc:
            if rollout.observation is None:
                episode = Episode(ep_seed, policy_label, error=f"{type(exc).__name__}: {exc}")
            else:
                episode = rollout.episode
        results.append(episode)
        if recorder is not None:
            if rollout.observer_error:
                recorder.result["error"] = rollout.observer_error
                recorder.result["ok"] = False
            if episode.success:
                recorder = None  # Keep the first win; continue scoring every attempt.
        if stop_on_win and episode.success:
            break
    return results


def _episode_score(ep: Episode) -> float:
    """Episode return: for multi-agent competitive envs (`N > 1`), use the best agent's return."""
    if len(ep.agent_returns) > 1:
        return max(ep.agent_returns.values())
    return ep.ret


def _record_score(record: dict[str, Any]) -> float:
    """Recorded episode return, using max per-agent return when trace has multi-agent dict rewards."""
    trace = record.get("trace")
    if isinstance(trace, list):
        totals: dict[str, float] = {}
        for line in trace:
            if not isinstance(line, dict) or line.get("type") != "step":
                continue
            rew = line.get("reward")
            if isinstance(rew, dict) and len(rew) > 1:
                for aid, val in rew.items():
                    totals[str(aid)] = totals.get(str(aid), 0.0) + float(val)
        if totals:
            return max(totals.values())
    return float(sum(record["rewards"]))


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
    parity_summary: dict[str, Any] | None = None,
    recorder: EpisodeRecorder | None = None,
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
    teacher_fn, teacher_err = _try_load_package_teacher(env)
    if (
        config.require_solvable
        and config.fail_fast_unsolved
        and teacher_fn is None
        and not _has_candidate_win(runs, verified)
    ):
        return _Evidence(None, [], list(runs), [None] * len(runs), 0.0, noop_wire, verified)

    cap = core.task.max_steps or config.episode_steps
    rollout = Rollout(env)
    noop = None
    if noop_raw is not None:
        want_noop = min(config.noop_steps, cap)
        if precomputed_noop is not None and (
            precomputed_noop.done or len(precomputed_noop.rewards) >= min(10, want_noop)
        ):
            noop = precomputed_noop
        else:
            noop_t0 = time.monotonic()
            noop_ep = rollout.reset(seed=config.seed + 100, policy="noop")
            while len(noop_ep.rewards) < want_noop and not noop_ep.done:
                rollout.step(noop_raw)
                if len(noop_ep.rewards) >= 10 and (time.monotonic() - noop_t0) >= 15.0:
                    break
            noop = noop_ep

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
            config.max_random_seconds is not None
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
        "random play: %d episodes, returns %s, %.1f steps/s",
        len(random_runs),
        [round(r.ret, 3) for r in random_runs],
        rate,
    )
    teacher_runs: list[Episode] = []
    timescale_teacher: dict[str, Any] | None = None
    claims_timescale = bool(getattr(core.capabilities, "timescale", False))
    if teacher_fn is not None:
        is_slow = is_slow_realtime or rate < 5.0
        parity_max = float((parity_summary or {}).get("parity_max_speed", 0.0) or 0.0)
        parity_base_sps = float((parity_summary or {}).get("baseline_sps", 0.0) or 0.0)
        step_hz = float(getattr(timing, "step_hz", 0.0) or 0.0) if timing is not None else 0.0

        # When 1x <-> Sx parity was already verified by TimingChecks, run closed-loop teacher
        # solvability directly at a parity-verified accelerated speed (stopping on first win)
        # instead of risking the whole build on a single slow 1x attempt.
        use_accelerated_primary = claims_timescale and parity_max >= 2.0
        primary_speed = min(parity_max, 4.0) if use_accelerated_primary else 1.0
        primary_opts = {"speed": float(primary_speed)} if use_accelerated_primary else None
        if use_accelerated_primary or is_slow:
            t_eps = max(1, int(config.max_teacher_attempts))
            stop_on_win = True
        else:
            t_eps = min(max(1, int(config.max_teacher_attempts)), max(1, config.episodes))
            stop_on_win = False

        t_wall0 = time.monotonic()
        teacher_runs = _run_teacher_episodes(
            env,
            teacher_fn,
            episodes=t_eps,
            seed=config.seed + 500,
            cap=cap,
            recorder=recorder,
            options=primary_opts,
            stop_on_win=stop_on_win,
            max_wall_s=config.max_teacher_seconds,
        )
        t_wall_primary = max(time.monotonic() - t_wall0, 1e-6)
        log.info(
            "teacher play (speed=%gx): %d attempt(s), wins %d/%d, returns %s",
            primary_speed,
            len(teacher_runs),
            sum(1 for r in teacher_runs if r.success),
            len(teacher_runs),
            [round(r.ret, 3) for r in teacher_runs],
        )

        if claims_timescale and any(r.success for r in teacher_runs):
            win_ep = next(r for r in teacher_runs if r.success)
            steps_primary = sum(len(r.rewards) for r in teacher_runs)
            sps_primary = max(steps_primary / t_wall_primary, 1e-6)
            base_sps = (
                parity_base_sps
                if (use_accelerated_primary and parity_base_sps > 0.0)
                else (rate if (use_accelerated_primary and rate > 0.0) else sps_primary)
            )
            per_speed: list[dict[str, Any]] = []
            max_verified = 1.0
            best_speedup = 1.0
            best_sps = base_sps

            def _gh_per_wh(sps_val: float, eff_val: float) -> float:
                if step_hz > 0.0:
                    return sps_val / step_hz
                return eff_val

            if use_accelerated_primary:
                eff_primary = sps_primary / max(base_sps, 1e-6)
                passed_primary = bool(win_ep.success and win_ep.error is None and eff_primary >= 1.25)
                per_speed.append(
                    {
                        "speed": float(primary_speed),
                        "seed": int(win_ep.seed),
                        "steps": len(win_ep.rewards),
                        "wall_s": round(t_wall_primary, 3),
                        "wall_sps": round(sps_primary, 2),
                        "effective_speedup": round(eff_primary, 2),
                        "game_hours_per_wall_hour": round(_gh_per_wh(sps_primary, eff_primary), 2),
                        "return": round(_episode_score(win_ep), 4),
                        "success": bool(win_ep.success),
                        "error": win_ep.error,
                        "passed": passed_primary,
                    }
                )
                if passed_primary:
                    max_verified = float(primary_speed)
                    best_speedup = eff_primary
                    best_sps = sps_primary

            higher_speeds = [
                spd
                for spd in SOLVABILITY_SPEED_LADDER
                if spd > primary_speed and (not use_accelerated_primary or spd <= parity_max)
            ]
            sweep_began = time.monotonic()
            try:
                for spd in higher_speeds:
                    if (
                        config.max_teacher_seconds is not None
                        and (time.monotonic() - sweep_began) >= config.max_teacher_seconds
                    ):
                        break
                    # Up to 2 attempts per higher rung (stop on first win) to tolerate 3D RNG variance.
                    rung_attempts = 2 if use_accelerated_primary else 1
                    best_rung_ep: Episode | None = None
                    best_rung_wall = 1e-6
                    unsupported = False
                    for attempt_i in range(rung_attempts):
                        s0 = time.monotonic()
                        try:
                            ep_try = _run_teacher_episodes(
                                env,
                                teacher_fn,
                                episodes=1,
                                seed=int(win_ep.seed) + attempt_i,
                                cap=cap,
                                options={"speed": float(spd)},
                            )[0]
                        except Exception as exc:
                            if spd > 2.0 and not best_rung_ep:
                                unsupported = True
                                per_speed.append(
                                    {
                                        "speed": float(spd),
                                        "seed": int(win_ep.seed),
                                        "success": False,
                                        "error": str(exc),
                                        "passed": False,
                                    }
                                )
                            break
                        wall_try = max(time.monotonic() - s0, 1e-6)
                        best_rung_ep = ep_try
                        best_rung_wall = wall_try
                        if ep_try.success and ep_try.error is None:
                            break
                    if unsupported or best_rung_ep is None:
                        break
                    sps_s = len(best_rung_ep.rewards) / best_rung_wall
                    eff = sps_s / max(base_sps, 1e-6)
                    min_gain = 1.05 if use_accelerated_primary else 1.10
                    faster = eff >= 1.25 and (max_verified <= 1.0 or eff > best_speedup * min_gain)
                    passed = bool(best_rung_ep.success and best_rung_ep.error is None and faster)
                    per_speed.append(
                        {
                            "speed": float(spd),
                            "seed": int(best_rung_ep.seed),
                            "steps": len(best_rung_ep.rewards),
                            "wall_s": round(best_rung_wall, 3),
                            "wall_sps": round(sps_s, 2),
                            "effective_speedup": round(eff, 2),
                            "game_hours_per_wall_hour": round(_gh_per_wh(sps_s, eff), 2),
                            "return": round(_episode_score(best_rung_ep), 4),
                            "success": bool(best_rung_ep.success),
                            "error": best_rung_ep.error,
                            "passed": passed,
                        }
                    )
                    if passed:
                        max_verified = float(spd)
                        best_speedup = eff
                        best_sps = sps_s
                    else:
                        break
            finally:
                try:
                    env.reset(seed=int(win_ep.seed), options={"speed": 1.0})
                except Exception:
                    pass
            timescale_teacher = {
                "seed": int(win_ep.seed),
                "baseline_sps": round(base_sps, 2),
                "max_verified_speed": max_verified,
                "effective_speedup": round(best_speedup, 2),
                "game_hours_per_wall_hour": round(_gh_per_wh(best_sps, best_speedup), 2),
                "per_speed": per_speed,
            }
            log.info(
                "teacher timescale sweep: max_verified=%gx (effective %.2fx, %.2f game-h/wall-h)",
                max_verified,
                best_speedup,
                timescale_teacher["game_hours_per_wall_hour"],
            )
        elif use_accelerated_primary:
            try:
                env.reset(seed=config.seed + 500, options={"speed": 1.0})
            except Exception:
                pass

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
        claims_timescale=claims_timescale,
        timescale_teacher=timescale_teacher,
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
        parity_summary: Callable[[], dict[str, Any] | None] | None = None,
        recorder: EpisodeRecorder | None = None,
    ):
        self.factory = factory
        self.config = config or ValidityConfig()
        self.runs = runs
        self._precomputed_noop = precomputed_noop
        self._parity_summary = parity_summary
        self.recorder = recorder
        self._evidence: _Evidence | Exception | None = None

    def check_tier(self, spec: CheckSpec) -> CheckTier | None:
        if spec.name == "agent_runs" and self.config.require_solvable:
            return CheckTier.REQUIRED
        if spec.name == "timescale_solvable" and self.config.require_timescale:
            return CheckTier.REQUIRED
        return spec.tier

    @property
    def evidence(self) -> _Evidence:
        if self._evidence is None:
            env = self.factory()
            try:
                pre_noop = self._precomputed_noop() if self._precomputed_noop is not None else None
                parity = self._parity_summary() if self._parity_summary is not None else None
                self._evidence = _collect(
                    env,
                    self.config,
                    self.runs,
                    precomputed_noop=pre_noop,
                    parity_summary=parity,
                    recorder=self.recorder,
                )
            except Exception as exc:
                self._evidence = exc
                raise Fail(f"validity rollouts failed: {type(exc).__name__}: {exc}") from exc
            finally:
                env.close()
        if isinstance(self._evidence, Exception):
            raise Skip("validity rollouts failed")
        return self._evidence

    def teacher_attempts(self) -> list[dict[str, Any]]:
        if not isinstance(self._evidence, _Evidence):
            return []
        return [
            {
                "attempt": i, "seed": ep.seed, "steps": ep.steps, "return": _episode_score(ep),
                "agent_returns": ep.agent_returns, "terminated": ep.terminated,
                "truncated": ep.truncated, "success": ep.success, "reason": ep.reason,
                "complete": ep.complete, "error": ep.error,
            }
            for i, ep in enumerate(self._evidence.teacher, 1)
        ]

    def measurements(self) -> dict[str, Any]:
        if not isinstance(self._evidence, _Evidence):
            return {}
        ev = self._evidence
        out: dict[str, Any] = {}
        if ev.noop is not None:
            out["do_nothing_return"] = round(ev.noop.ret, 4)
            out["do_nothing"] = {
                "seed": ev.noop.seed, "steps": ev.noop.steps,
                "agent_returns": ev.noop.agent_returns, **ev.noop.reward_summary(),
            }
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
        if ev.timescale_teacher is not None:
            out["max_verified_speed"] = ev.timescale_teacher["max_verified_speed"]
            out["timescale_effective_speedup"] = ev.timescale_teacher["effective_speedup"]
            if "game_hours_per_wall_hour" in ev.timescale_teacher:
                out["game_hours_per_wall_hour"] = ev.timescale_teacher["game_hours_per_wall_hour"]
            out["timescale_sweep"] = ev.timescale_teacher["per_speed"]
        return out

    @check("validity", tier=CheckTier.REQUIRED)
    def random_signal(self) -> dict:
        ev = self.evidence
        if not ev.random:
            raise Skip("random play skipped (require_solvable has no verified winning runs)")
        if ev.noop is not None:
            if ev.noop.error:
                raise Fail(f"do-nothing episode errored: {ev.noop.error}")
            if ev.noop.success or _episode_score(ev.noop) > 0:
                terms = sorted(ev.noop.reward_term_totals.items(), key=lambda pair: -abs(pair[1]))
                top = ", ".join(f"{k}={v:+.4g}" for k, v in terms[:5] if v)
                raise Fail(
                    f"doing nothing produced success or a positive return "
                    f"(seed={ev.noop.seed}, steps={ev.noop.steps}, score={_episode_score(ev.noop):+.4g}"
                    f"{'; ' + top if top else ''})"
                )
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
        random_mean = float(np.mean([_episode_score(r) for r in ev.random]))

        # When a package provides `teacher.py`, verify solvability directly: teacher > random & > 0.
        if ev.teacher_error:
            raise Fail(f"package teacher.py failed to load: {ev.teacher_error}")
        if ev.teacher:
            for run in ev.teacher:
                if not all(math.isfinite(v) for v in run.rewards + run.progress):
                    raise Fail(f"teacher episode produced non-finite reward (seed {run.seed})")
                if run.error:
                    raise Fail(f"teacher episode errored (seed {run.seed}): {run.error}")
                if not run.complete:
                    raise Fail(f"teacher episode hit step cap without ending (seed {run.seed})")
            teacher_mean = float(np.mean([_episode_score(r) for r in ev.teacher]))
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
        teacher_rewards = [r for run in ev.teacher for r in run.rewards]
        teacher_pos_share = (
            float(np.mean([r > 0.0 for r in teacher_rewards])) if teacher_rewards else None
        )
        if positive_share == 0.0:
            raise Warn(
                "0.0% of random-play steps earned a positive reward (all variation came from "
                "penalties/costs); add dense positive shaping terms (progress, damage, pickups, "
                "objectives) so RL policies receive learning signal early in the episode"
            )
        if share < self.config.min_dense:
            raise Warn(
                f"only {share:.1%} of random-play steps earn anything beyond the usual "
                f"{idle:.4g} (aim for {self.config.min_dense:.0%}). Dense rewards train more "
                "easily: pay for progress every step when possible"
            )
        if teacher_pos_share is not None and teacher_pos_share < self.config.min_dense:
            raise Warn(
                f"only {teacher_pos_share:.1%} of teacher steps earned a positive reward "
                f"(aim for {self.config.min_dense:.0%}); add denser intermediate progress/combat shaping"
            )
        out = {"nonzero_share": share, "positive_share": positive_share}
        if teacher_pos_share is not None:
            out["teacher_positive_share"] = teacher_pos_share
        return out

    @check("validity", tier=CheckTier.ADVISORY)
    def agent_runs(self) -> dict:
        ev = self.evidence
        verdict_err = Fail if self.config.require_solvable else Warn
        teacher_wins = [_episode_score(e) for e in ev.teacher if e.success]
        teacher_losses = [_episode_score(e) for e in ev.teacher if not e.success]
        if not ev.runs and not teacher_wins:
            if ev.teacher:
                raise verdict_err(
                    f"live teacher ran {len(ev.teacher)} episode(s) with 0 wins and no "
                    "recorded winning runs exist; solvability not verified"
                )
            raise verdict_err(
                "solvability not verified (ship a winning `<pkg>.teacher` or run "
                "`vidyagym play <env> --policy <baseline.py:fn>` / `--policy jev` to record a win)"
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
            ret = _record_score(record)
            if again is not None and (
                again.success != bool(record["success"])
                or not math.isclose(_episode_score(again), ret)
            ):
                raise verdict_err(
                    f"{name}: replaying the recording gave success={again.success} return "
                    f"{_episode_score(again):.4g}, but it recorded success={record['success']} return "
                    f"{ret:.4g}; the game is not deterministic as claimed, or the file changed"
                )
            (wins if record["success"] else losses).append(ret)

        total_runs = len(ev.runs)
        # If no current-code recorded win exists (either no `evidence/runs/` files or only
        # older-code recordings), a live win from `<pkg>.teacher` on this exact code satisfies
        # solvability without requiring a duplicate `vidyagym play --record` pass.
        if not wins and teacher_wins and (not ev.runs or older_only):
            wins = list(teacher_wins)
            losses.extend(teacher_losses)
            total_runs = len(ev.teacher)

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
        losses += [_episode_score(e) for e in played if not e.success]
        if losses and min(wins) <= max(losses):
            raise verdict_err(
                f"a successful run earned {min(wins):.4g}, but an episode that didn't succeed "
                f"earned {max(losses):.4g}; success should out-earn every failure"
            )
        random_mean = float(np.mean([_episode_score(r) for r in ev.random])) if ev.random else None
        if random_mean is not None and float(np.mean(wins)) <= random_mean:
            raise verdict_err(
                f"winning agent runs averaged {float(np.mean(wins)):.4g}, not above random play "
                f"({random_mean:.4g}); reward signal does not separate skill from random"
            )
        return {
            "runs": float(total_runs),
            "wins": float(len(wins)),
            "min_win": min(wins),
        }

    @check("validity", tier=CheckTier.CLAIMED)
    def timescale_solvable(self) -> str:
        """When `timescale` is claimed, verify the default teacher still wins faster at >= 2x."""
        ev = self.evidence
        if not ev.claims_timescale:
            if self.config.require_timescale:
                raise Fail("adapter does not claim timescale (--require-timescale)")
            raise Skip("adapter does not claim timescale")
        if not ev.teacher:
            if self.config.require_timescale:
                raise Fail("no package teacher available to verify accelerated solvability")
            raise Skip("no package teacher to test accelerated solvability")
        if not any(r.success for r in ev.teacher):
            raise Fail("default teacher did not win; cannot verify accelerated solvability")
        sweep = ev.timescale_teacher or {}
        max_spd = float(sweep.get("max_verified_speed", 1.0))
        eff = float(sweep.get("effective_speedup", 1.0))
        gh = sweep.get("game_hours_per_wall_hour")
        if max_spd < 2.0:
            first = (sweep.get("per_speed") or [{}])[0]
            detail = (
                f"error={first.get('error')}"
                if first.get("error")
                else f"success={first.get('success')}, speedup={first.get('effective_speedup')}x"
            )
            raise Fail(f"teacher failed to beat task faster at speed>=2.0 ({detail})")
        suffix = f", {gh:.2f} game-h/wall-h" if isinstance(gh, (int, float)) else ""
        return f"teacher wins up to {max_spd:g}x (effective {eff:.2f}x wall-clock speedup{suffix})"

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
