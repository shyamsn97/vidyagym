"""Stable-Baselines3 / sb3-contrib training & evaluation runner for VidyaGym."""

from __future__ import annotations

import json
import math
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.train.extractors import build_features_extractor_class, require_train_deps
from vidyagym.train.schema import TrainConfig, resolve_model_schema
from vidyagym.train.wrappers import VidyaActionMasker, wrap_for_sb3


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")


def _select_algo_class(algo_name: str, sb3: Any, sb3_contrib: Any) -> Any:
    if algo_name == "maskable_ppo":
        return sb3_contrib.MaskablePPO
    if algo_name == "recurrent_ppo":
        return sb3_contrib.RecurrentPPO
    if algo_name == "ppo":
        return sb3.PPO
    raise ValueError(f"Unsupported algorithm {algo_name!r}")


def _policy_name(algo_name: str) -> str:
    if algo_name == "recurrent_ppo":
        return "MultiInputLstmPolicy"
    return "MultiInputPolicy"


def _run_episodes(
    env: VidyaActionMasker,
    *,
    model: Any | None = None,
    algo_name: str = "ppo",
    episodes: int = 3,
    deterministic: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Run `episodes` episodes using either random actions (model=None) or a trained SB3 model."""
    returns: list[float] = []
    lengths: list[int] = []
    wins = 0
    for ep in range(max(1, episodes)):
        obs, info = env.reset(seed=seed + ep)
        ep_ret = 0.0
        ep_len = 0
        lstm_states = None
        ep_start = np.ones((1,), dtype=bool)
        done = False
        while not done:
            if model is None:
                if isinstance(env.action_space, gym.spaces.Discrete):
                    mask = env.action_masks()
                    valid = np.flatnonzero(mask)
                    action = int(np.random.default_rng(seed + ep * 997 + ep_len).choice(valid))
                else:
                    action = env.action_space.sample()
            else:
                if algo_name == "maskable_ppo":
                    action, _ = model.predict(
                        obs, action_masks=env.action_masks(), deterministic=deterministic
                    )
                elif algo_name == "recurrent_ppo":
                    action, lstm_states = model.predict(
                        obs,
                        state=lstm_states,
                        episode_start=ep_start,
                        deterministic=deterministic,
                    )
                    ep_start = np.zeros((1,), dtype=bool)
                else:
                    action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
            ep_len += 1
            done = bool(terminated or truncated)
        returns.append(ep_ret)
        lengths.append(ep_len)
        if isinstance(info, dict) and info.get("success"):
            wins += 1
    mean_ret = float(np.mean(returns)) if returns else 0.0
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    return {
        "episodes": len(returns),
        "returns": [round(r, 4) for r in returns],
        "mean_return": round(mean_ret, 4),
        "mean_length": round(mean_len, 2),
        "win_rate": round(wins / max(1, len(returns)), 4),
    }


def _make_single_env(
    env_id: str,
    *,
    obs_mode: str,
    include_text: bool,
    text_buckets: int,
    symlog_state: bool,
    timescale: float | None = None,
    frame: str | None = None,
    make_kwargs: dict[str, Any] | None = None,
    env_factory: Callable[[], gym.Env] | None = None,
) -> VidyaActionMasker:
    if env_factory is not None:
        raw_env = env_factory()
    else:
        import vidyagym

        kw = dict(make_kwargs or {})
        if timescale is not None:
            kw.setdefault("speed", timescale)
        if frame is not None:
            kw.setdefault("frame", frame)
        raw_env = vidyagym.make(env_id, **kw)
    return wrap_for_sb3(
        raw_env,
        obs_mode=obs_mode,
        include_text=include_text,
        text_buckets=text_buckets,
        symlog_state=symlog_state,
    )


def _save_meta(out_dir: Path, config: TrainConfig, active_keys: tuple[str, ...]) -> None:
    _atomic_write_json(
        out_dir / "vidyagym_meta.json",
        {
            "env_id": config.env_id,
            "obs_mode": config.obs_mode,
            "include_text": config.include_text,
            "text_buckets": config.model_schema.text.buckets,
            "symlog_state": config.model_schema.state.symlog_inputs,
            "algo": config.model_schema.algo.name,
            "active_keys": list(active_keys),
            "model_schema": config.model_schema.model_dump(mode="json"),
        },
    )


def read_status(run_dir: str | Path) -> dict[str, Any]:
    """Read `runs/<id>/status.json` for agent/CLI monitoring."""
    path = Path(run_dir) / "status.json"
    if not path.is_file():
        raise FileNotFoundError(f"No status.json found in {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_timescale(value: float | str | None) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("", "auto"):
            return "auto"
        return float(low)
    return float(value)


def _resolve_auto_timescale(
    probe_env: VidyaActionMasker,
    *,
    seed: int,
    log: Callable[[str], None],
) -> float:
    """Measure step overhead and probe the fastest safe speedup when the bridge claims timescale."""
    raw = getattr(probe_env, "unwrapped", None)
    caps = getattr(raw, "capabilities", None)
    if not getattr(caps, "timescale", False):
        log("[train] auto-timescale: 1.0x (adapter does not claim timescale)")
        return 1.0

    timing_cfg = getattr(raw, "timing_config", None)
    step_hz = float(getattr(timing_cfg, "step_hz", 4.0) or 4.0)
    until = str(getattr(timing_cfg, "until", "period"))

    # Discard a few cold-start warmup steps (shader compilation / first-frame spikes),
    # then measure steady-state act + observe overhead over 10 real steps at 1x.
    overheads: list[float] = []
    for step_idx in range(18):
        if isinstance(probe_env.action_space, gym.spaces.Discrete):
            mask = probe_env.action_masks()
            valid = np.flatnonzero(mask)
            act: Any = int(valid[0]) if len(valid) else 0
        else:
            act = probe_env.action_space.sample()
        _, _, term, trunc, info = probe_env.step(act)
        if step_idx >= 8:
            tinfo = (info or {}).get("timing") or {}
            sc = tinfo.get("send_control_duration")
            go = tinfo.get("get_obs_duration")
            if sc is not None and go is not None:
                overheads.append(float(sc) + float(go))
        if term or trunc:
            probe_env.reset(seed=seed)

    p75_overhead = float(np.percentile(overheads, 75)) if overheads else 0.06
    # Leave >= 2.5x headroom above steady-state p75 I/O overhead so live timescale
    # doesn't shift observation/control lag across step boundaries.
    min_period = max(0.02, p75_overhead * 2.5)
    candidates = [8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0]
    for cand in candidates:
        if cand <= 1.0:
            break
        if until == "period" and (1.0 / (step_hz * cand)) < min_period:
            continue
        try:
            probe_env.reset(seed=seed, options={"speed": cand})
            log(
                f"[train] auto-timescale: selected {cand:g}x "
                f"({step_hz * cand:.1f} Hz wall-clock, steady-state act+obs p75={p75_overhead * 1000:.0f} ms)"
            )
            return cand
        except Exception as exc:
            log(f"[train] auto-timescale: speed={cand:g}x rejected ({exc}); trying slower...")

    log(f"[train] auto-timescale: staying at 1.0x (steady-state act+obs p75={p75_overhead * 1000:.0f} ms)")
    return 1.0


def train(
    env_id: str,
    *,
    total_timesteps: int = 20_000,
    obs_mode: str = "auto",
    include_text: bool = False,
    arch: str = "auto",
    arch_file: str | Path | None = None,
    algo: str = "auto",
    num_envs: int = 1,
    timescale: float | str | None = "auto",
    frame: str | None = None,
    seed: int = 0,
    device: str = "auto",
    eval_every: int = 4_000,
    eval_episodes: int = 3,
    baseline_episodes: int = 3,
    teacher: str | Callable[..., Any] | None = None,
    bc_episodes: int | None = None,
    bc_top_pct: float = 0.5,
    bc_epochs: int = 10,
    bc_lr: float = 1e-3,
    critic_warmup_steps: int | None = None,
    kl_coef: float | None = None,
    out_dir: str | Path = "runs/vidyagym-ppo",
    resume: str | Path | None = None,
    learning_rate: float | None = None,
    n_steps: int | None = None,
    batch_size: int | None = None,
    make_kwargs: dict[str, Any] | None = None,
    env_factory: Callable[[], gym.Env] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train a Stable-Baselines3 / sb3-contrib RL policy on any VidyaGym environment."""
    torch, sb3, sb3_contrib = require_train_deps()
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    log = on_progress or (lambda msg: None)
    run_dir = Path(out_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.jsonl"

    # Probe one wrapped env (reset once so capabilities and action masks are discovered).
    parsed_timescale = _parse_timescale(timescale)
    initial_speed = parsed_timescale if isinstance(parsed_timescale, float) else None
    probe_env = _make_single_env(
        env_id,
        obs_mode=obs_mode,
        include_text=include_text,
        text_buckets=256,
        symlog_state=True,
        timescale=initial_speed,
        frame=frame,
        make_kwargs=make_kwargs,
        env_factory=env_factory,
    )
    probe_env.reset(seed=seed)

    resolved_timescale: float | None
    if parsed_timescale == "auto" and env_factory is None:
        resolved_timescale = _resolve_auto_timescale(probe_env, seed=seed, log=log)
        if resolved_timescale > 1.0:
            probe_env.close()
            probe_env = _make_single_env(
                env_id,
                obs_mode=obs_mode,
                include_text=include_text,
                text_buckets=256,
                symlog_state=True,
                timescale=resolved_timescale,
                frame=frame,
                make_kwargs=make_kwargs,
                env_factory=env_factory,
            )
            probe_env.reset(seed=seed)
    elif isinstance(parsed_timescale, float):
        resolved_timescale = parsed_timescale
    else:
        resolved_timescale = None

    if baseline_episodes > 0:
        log(f"[train] running {baseline_episodes} random baseline episode(s)...")
        base = _run_episodes(probe_env, model=None, episodes=baseline_episodes, seed=seed)
        random_mean_return: float | None = base["mean_return"]
        log(f"[train] random baseline mean_return={base['mean_return']:.3f}")
    else:
        random_mean_return = None

    schema = resolve_model_schema(
        arch,
        obs_space=probe_env.observation_space,
        has_action_mask=probe_env.has_masking,
        arch_file=arch_file,
        algo_override=algo,
    )
    if learning_rate is not None:
        schema.algo.learning_rate = float(learning_rate)
    if n_steps is not None:
        schema.algo.n_steps = int(n_steps)
    if batch_size is not None:
        schema.algo.batch_size = int(batch_size)
    # Keep n_steps & batch_size sane for small smoke runs.
    if total_timesteps < schema.algo.n_steps:
        schema.algo.n_steps = max(16, total_timesteps)
    if schema.algo.batch_size > schema.algo.n_steps * max(1, num_envs):
        schema.algo.batch_size = max(16, schema.algo.n_steps * max(1, num_envs))

    # Resolve teacher / BC defaults when `--teacher` is provided.
    eff_bc_episodes = (
        int(bc_episodes) if bc_episodes is not None else (20 if teacher is not None else 0)
    )
    eff_warmup_steps = (
        int(critic_warmup_steps)
        if critic_warmup_steps is not None
        else (min(512, max(64, total_timesteps // 4)) if teacher is not None else 0)
    )
    eff_kl_coef = (
        float(kl_coef) if kl_coef is not None else (0.05 if teacher is not None else 0.0)
    )

    config = TrainConfig(
        env_id=env_id,
        total_timesteps=total_timesteps,
        obs_mode=obs_mode,  # type: ignore[arg-type]
        include_text=include_text,
        arch=arch,
        num_envs=num_envs,
        timescale=resolved_timescale,
        frame=frame,
        seed=seed,
        device=device,
        eval_every=eval_every,
        eval_episodes=eval_episodes,
        baseline_episodes=baseline_episodes,
        teacher=teacher if isinstance(teacher, str) else ("callable" if teacher is not None else None),
        bc_episodes=eff_bc_episodes,
        bc_top_pct=bc_top_pct,
        bc_epochs=bc_epochs,
        bc_lr=bc_lr,
        critic_warmup_steps=eff_warmup_steps,
        kl_coef=eff_kl_coef,
        out_dir=str(run_dir),
        model_schema=schema,
        make_kwargs=dict(make_kwargs or {}),
    )
    _atomic_write_json(run_dir / "config.json", config.model_dump(mode="json"))
    active_keys = getattr(probe_env.env, "active_keys", ())
    _save_meta(run_dir, config, active_keys)

    t_start = time.monotonic()
    status: dict[str, Any] = {
        "state": "running",
        "env_id": env_id,
        "algo": schema.algo.name,
        "step": 0,
        "total_steps": total_timesteps,
        "pct": 0.0,
        "fps": 0.0,
        "elapsed_s": 0.0,
        "eta_s": None,
        "random_mean_return": random_mean_return,
        "teacher_mean_return": None,
        "bc_eval_return": None,
        "latest_ep_rew_mean": None,
        "best_eval_return": None,
        "best_win_rate": 0.0,
        "lift_over_random": None,
        "timescale": resolved_timescale,
        "error": None,
    }
    _atomic_write_json(status_path, status)

    # 2. Build vectorized training env (keep `action_masks` visible above Monitor for MaskablePPO!).
    class _MaskableMonitor(Monitor):
        def action_masks(self) -> np.ndarray:
            return self.env.action_masks()  # type: ignore[attr-defined]

    def _wrap_monitor(e: gym.Env) -> gym.Env:
        return _MaskableMonitor(e)

    env_fns: list[Callable[[], gym.Env]] = [lambda: _wrap_monitor(probe_env)]
    for _ in range(1, max(1, num_envs)):
        env_fns.append(
            lambda: _wrap_monitor(
                _make_single_env(
                    env_id,
                    obs_mode=obs_mode,
                    include_text=include_text,
                    text_buckets=schema.text.buckets,
                    symlog_state=schema.state.symlog_inputs,
                    timescale=resolved_timescale,
                    frame=frame,
                    make_kwargs=make_kwargs,
                    env_factory=env_factory,
                )
            )
        )
    vec_env = DummyVecEnv(env_fns)

    algo_cls = _select_algo_class(schema.algo.name, sb3, sb3_contrib)
    ExtractorCls = build_features_extractor_class()
    policy_kwargs: dict[str, Any] = {
        "features_extractor_class": ExtractorCls,
        "features_extractor_kwargs": {"schema": schema.model_dump(mode="json")},
    }
    if schema.algo.name == "recurrent_ppo":
        policy_kwargs["lstm_hidden_size"] = schema.fusion.lstm_hidden_size

    if resume is not None:
        resume_path = Path(resume)
        if resume_path.is_dir():
            resume_path = resume_path / "last_model.zip"
        model = algo_cls.load(
            str(resume_path),
            env=vec_env,
            device=device,
            custom_objects={"features_extractor_class": ExtractorCls},
        )
    else:
        model = algo_cls(
            _policy_name(schema.algo.name),
            vec_env,
            learning_rate=schema.algo.learning_rate,
            n_steps=schema.algo.n_steps,
            batch_size=schema.algo.batch_size,
            n_epochs=schema.algo.n_epochs,
            gamma=schema.algo.gamma,
            gae_lambda=schema.algo.gae_lambda,
            ent_coef=schema.algo.ent_coef,
            clip_range=schema.algo.clip_range,
            vf_coef=schema.algo.vf_coef,
            max_grad_norm=schema.algo.max_grad_norm,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=device,
            verbose=0,
        )

    bc_dataset = None
    bc_ref_policy = None
    kl_rng = np.random.default_rng(seed + 777)

    if teacher is not None and eff_bc_episodes > 0 and resume is None:
        from vidyagym.train.bc import (
            collect_teacher_demos,
            load_teacher,
            run_behavioral_cloning,
            run_critic_warmup,
            snapshot_bc_reference,
        )

        log(f"[train] loading teacher={teacher!r} for BC bootstrap...")
        teacher_fn = load_teacher(teacher, env_id, probe_env)
        bc_dataset = collect_teacher_demos(
            probe_env,
            teacher_fn,
            episodes=eff_bc_episodes,
            seed=seed + 1_000,
            top_pct=bc_top_pct,
            on_progress=log,
        )
        status["teacher_mean_return"] = bc_dataset.teacher_mean_return
        _append_jsonl(
            metrics_path,
            {
                "kind": "teacher",
                "teacher_mean_return": bc_dataset.teacher_mean_return,
                "kept_mean_return": bc_dataset.kept_mean_return,
                "kept_episodes": bc_dataset.kept_episodes,
                "total_episodes": bc_dataset.total_episodes,
                "transitions": bc_dataset.transitions,
                "action_histogram": bc_dataset.action_histogram,
            },
        )
        bc_stats = run_behavioral_cloning(
            model,
            bc_dataset,
            epochs=bc_epochs,
            batch_size=schema.algo.batch_size,
            lr=bc_lr,
            seed=seed,
            on_progress=log,
        )
        _append_jsonl(metrics_path, {"kind": "bc", **bc_stats})

        # Evaluate post-BC student on unseen eval seeds and checkpoint if best.
        if eval_episodes > 0:
            bc_ev = _run_episodes(
                probe_env,
                model=model,
                algo_name=schema.algo.name,
                episodes=eval_episodes,
                deterministic=True,
                seed=seed + 10_000,
            )
            status["bc_eval_return"] = bc_ev["mean_return"]
            status["best_eval_return"] = bc_ev["mean_return"]
            status["best_win_rate"] = bc_ev["win_rate"]
            if status["random_mean_return"] is not None:
                status["lift_over_random"] = round(
                    bc_ev["mean_return"] - status["random_mean_return"], 4
                )
            model.save(str(run_dir / "best_model.zip"))
            _append_jsonl(metrics_path, {"kind": "bc_eval", "step": 0, **bc_ev})
            log(
                f"[bc] post-BC unseen eval_return={bc_ev['mean_return']:.3f} "
                f"(teacher={bc_dataset.teacher_mean_return:.3f}, "
                f"random={status['random_mean_return']})"
            )

        if eff_kl_coef > 0.0:
            bc_ref_policy = snapshot_bc_reference(model)

        if eff_warmup_steps > 0 and total_timesteps > 0:
            warmup_stats = run_critic_warmup(
                model,
                probe_env,
                algo_name=schema.algo.name,
                steps=eff_warmup_steps,
                lr=schema.algo.learning_rate,
                batch_size=schema.algo.batch_size,
                gamma=schema.algo.gamma,
                gae_lambda=schema.algo.gae_lambda,
                seed=seed + 2_000,
                on_progress=log,
            )
            _append_jsonl(metrics_path, {"kind": "critic_warmup", **warmup_stats})

        _atomic_write_json(status_path, status)

    stop_requested = {"flag": False}
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        log(f"[train] received signal {signum}; stopping cleanly after current rollout...")

    try:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    except ValueError:
        pass  # non-main thread

    class _TelemetryCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self._next_eval = eval_every if eval_every > 0 else total_timesteps + 1

        def _on_step(self) -> bool:
            return not stop_requested["flag"]

        def _on_rollout_end(self) -> None:
            step = int(self.num_timesteps)
            elapsed = max(1e-6, time.monotonic() - t_start)
            fps = step / elapsed
            pct = min(100.0, 100.0 * step / max(1, total_timesteps))
            eta = (total_timesteps - step) / fps if fps > 0 and step < total_timesteps else 0.0

            ep_buf = list(getattr(self.model, "ep_info_buffer", []) or [])
            ep_rew = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else None
            ep_len = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else None

            logger_vals = dict(getattr(self.model.logger, "name_to_value", {}) or {})
            loss = logger_vals.get("train/loss")
            if loss is not None and not math.isfinite(float(loss)):
                status["state"] = "failed"
                status["error"] = f"non-finite training loss ({loss}) at step {step}"
                stop_requested["flag"] = True

            record: dict[str, Any] = {
                "kind": "rollout",
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "fps": round(fps, 2),
                "ep_rew_mean": round(ep_rew, 4) if ep_rew is not None else None,
                "ep_len_mean": round(ep_len, 2) if ep_len is not None else None,
                "loss": round(float(loss), 6) if loss is not None and math.isfinite(float(loss)) else None,
                "policy_loss": logger_vals.get("train/policy_gradient_loss"),
                "value_loss": logger_vals.get("train/value_loss"),
                "entropy_loss": logger_vals.get("train/entropy_loss"),
            }
            _append_jsonl(metrics_path, record)

            status.update(
                {
                    "step": step,
                    "pct": round(pct, 2),
                    "fps": round(fps, 2),
                    "elapsed_s": round(elapsed, 2),
                    "eta_s": round(eta, 1),
                    "latest_ep_rew_mean": record["ep_rew_mean"],
                }
            )

            # Periodic evaluation on the warm probe_env.
            if step >= self._next_eval and eval_episodes > 0 and not stop_requested["flag"]:
                self._next_eval = step + eval_every
                ev = _run_episodes(
                    probe_env,
                    model=self.model,
                    algo_name=schema.algo.name,
                    episodes=eval_episodes,
                    deterministic=True,
                    seed=seed + 10_000,
                )
                # When num_envs == 1, probe_env is shared with the training VecEnv and
                # _run_episodes leaves it terminated/truncated. Reset the VecEnv so the
                # next collect_rollouts() starts cleanly instead of stepping a done env.
                if num_envs == 1 and self.model.env is not None:
                    self.model._last_obs = self.model.env.reset()
                    self.model._last_episode_starts = np.ones(
                        (self.model.env.num_envs,), dtype=bool
                    )
                ev_record = {"kind": "eval", "step": step, **ev}
                _append_jsonl(metrics_path, ev_record)
                best = status["best_eval_return"]
                if best is None or ev["mean_return"] >= best:
                    status["best_eval_return"] = ev["mean_return"]
                    status["best_win_rate"] = ev["win_rate"]
                    self.model.save(str(run_dir / "best_model.zip"))
                if status["random_mean_return"] is not None:
                    status["lift_over_random"] = round(
                        status["best_eval_return"] - status["random_mean_return"], 4
                    )
                log(
                    f"[train] step={step}/{total_timesteps} ({pct:.0f}%) "
                    f"fps={fps:.1f} eval_return={ev['mean_return']:.3f} "
                    f"best={status['best_eval_return']:.3f}"
                )
            else:
                log(
                    f"[train] step={step}/{total_timesteps} ({pct:.0f}%) "
                    f"fps={fps:.1f} ep_rew={record['ep_rew_mean']}"
                )

            if bc_ref_policy is not None and bc_dataset is not None and eff_kl_coef > 0.0:
                from vidyagym.train.bc import apply_forward_kl_step

                apply_forward_kl_step(
                    self.model,
                    bc_ref_policy,
                    bc_dataset,
                    kl_coef=eff_kl_coef,
                    batch_size=schema.algo.batch_size,
                    rng=kl_rng,
                )

            _atomic_write_json(status_path, status)

    try:
        if total_timesteps > 0:
            log(
                f"[train] starting {schema.algo.name} on {env_id} "
                f"(steps={total_timesteps}, obs_mode={obs_mode}, arch={arch}, device={device})"
            )
            model.learn(total_timesteps=total_timesteps, callback=_TelemetryCallback())
        model.save(str(run_dir / "last_model.zip"))
        if not (run_dir / "best_model.zip").is_file():
            model.save(str(run_dir / "best_model.zip"))
            if eval_episodes > 0 and not stop_requested["flag"]:
                ev = _run_episodes(
                    probe_env,
                    model=model,
                    algo_name=schema.algo.name,
                    episodes=eval_episodes,
                    deterministic=True,
                    seed=seed + 20_000,
                )
                _append_jsonl(metrics_path, {"kind": "eval", "step": status["step"], **ev})
                status["best_eval_return"] = ev["mean_return"]
                status["best_win_rate"] = ev["win_rate"]
                if status["random_mean_return"] is not None:
                    status["lift_over_random"] = round(
                        ev["mean_return"] - status["random_mean_return"], 4
                    )
        if status["state"] == "running":
            status["state"] = "stopped" if stop_requested["flag"] else "completed"
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        try:
            model.save(str(run_dir / "last_model.zip"))
        except Exception:
            pass
        _atomic_write_json(status_path, status)
        raise
    finally:
        status["elapsed_s"] = round(time.monotonic() - t_start, 2)
        _atomic_write_json(status_path, status)
        try:
            vec_env.close()
        except Exception:
            pass
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass

    return status


def eval_checkpoint(
    model_path: str | Path,
    *,
    env_id: str | None = None,
    episodes: int = 5,
    deterministic: bool = True,
    seed: int = 0,
    device: str = "auto",
    timescale: float | None = 1.0,
    make_kwargs: dict[str, Any] | None = None,
    env_factory: Callable[[], gym.Env] | None = None,
) -> dict[str, Any]:
    """Evaluate a saved SB3 checkpoint (defaults to 1x real-time parity)."""
    _, sb3, sb3_contrib = require_train_deps()
    ckpt = Path(model_path).expanduser().resolve()
    meta_path = ckpt.parent / "vidyagym_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    target_env = env_id or meta.get("env_id")
    if not target_env and env_factory is None:
        raise ValueError("Provide --env <id>/<task> or ensure vidyagym_meta.json sits beside the model")

    env = _make_single_env(
        target_env or "custom",
        obs_mode=meta.get("obs_mode", "auto"),
        include_text=bool(meta.get("include_text", False)),
        text_buckets=int(meta.get("text_buckets", 256)),
        symlog_state=bool(meta.get("symlog_state", True)),
        timescale=timescale if env_factory is None else None,
        make_kwargs=make_kwargs,
        env_factory=env_factory,
    )
    algo_name = str(meta.get("algo", "ppo"))
    algo_cls = _select_algo_class(algo_name, sb3, sb3_contrib)
    ExtractorCls = build_features_extractor_class()
    try:
        model = algo_cls.load(
            str(ckpt),
            device=device,
            custom_objects={"features_extractor_class": ExtractorCls},
        )
        res = _run_episodes(
            env,
            model=model,
            algo_name=algo_name,
            episodes=episodes,
            deterministic=deterministic,
            seed=seed,
        )
        return {"model": str(ckpt), "env_id": target_env, "algo": algo_name, **res}
    finally:
        env.close()


__all__ = ["eval_checkpoint", "read_status", "train"]
