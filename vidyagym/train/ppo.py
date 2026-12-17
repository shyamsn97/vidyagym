"""CleanRL-style pure-PyTorch PPO fine-tuning + held-out evaluation (1-agent & N-agent)."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.api import make
from vidyagym.gym.policies.loader import load_teacher
from vidyagym.train.bc import _is_done, collect_teacher_demos, train_bc
from vidyagym.train.policy import VidyaPolicy, _require_torch, extract_agent_obs, single_agent_action_space


def _param_vec(net) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in net.parameters()])


def train_ppo(
    env: gym.Env,
    policy: VidyaPolicy,
    *,
    seeds: Sequence[int],
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 1e-4,
    clip_coef: float = 0.2,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    critic_warmup_epochs: int = 0,
    ref_kl: float = 0.0,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run on-policy rollouts across `seeds` and apply clipped PPO updates to `policy`.

    For BC -> PPO handoff, pass `critic_warmup_epochs > 0` (fits the critic head while keeping
    the actor/trunk frozen so untrained value estimates do not shock BC weights) and
    `ref_kl > 0` (KL anchor to the pre-PPO policy snapshot).
    """
    torch, nn = _require_torch()
    policy.check_env(env)
    agents, _ = single_agent_action_space(env)
    cap = max_steps or getattr(getattr(env.unwrapped, "task", None), "max_steps", None) or 500
    before = _param_vec(policy.net)

    buf_px: list[np.ndarray] = []
    buf_st: list[np.ndarray] = []
    buf_d: list[np.ndarray] = []
    buf_c: list[np.ndarray] = []
    buf_lp: list[float] = []
    buf_val: list[float] = []
    buf_ret: list[float] = []
    buf_adv: list[float] = []
    ep_returns: list[float] = []

    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        per_agent: dict[str, list[tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, float, float, float]]] = {
            a: [] for a in agents
        }
        for _ in range(cap):
            is_multi = isinstance(obs, Mapping) and all(a in obs for a in agents)
            step_data: dict[str, tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, float, float]] = {}
            if is_multi:
                action: Any = {}
                for aid in agents:
                    act_a, d_a, c_a, lp_a, v_a = policy.act_single(obs[aid], deterministic=False)
                    action[aid] = act_a
                    px, st = extract_agent_obs(obs[aid], pixel_size=policy.pixel_size)
                    step_data[aid] = (px, st, d_a, c_a, lp_a, v_a)
            else:
                act_a, d_a, c_a, lp_a, v_a = policy.act_single(obs, deterministic=False)
                action = act_a
                px, st = extract_agent_obs(obs, pixel_size=policy.pixel_size)
                step_data[agents[0]] = (px, st, d_a, c_a, lp_a, v_a)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = _is_done(terminated, truncated)
            for aid, (px, st, d_a, c_a, lp_a, v_a) in step_data.items():
                r = float(reward.get(aid, 0.0)) if isinstance(reward, Mapping) else float(reward)
                per_agent[aid].append((px, st, d_a, c_a, lp_a, v_a, r))
            obs = next_obs
            if done:
                break

        totals = []
        for aid, traj in per_agent.items():
            if not traj:
                continue
            totals.append(sum(t[6] for t in traj))
            gae = 0.0
            next_v = 0.0
            # A branch horizon (including the collector cap) is not a game loss.
            terminal = terminated
            if isinstance(terminated, Mapping):
                terminal = terminated["__all__"] or terminated.get(aid, False)
            if not terminal:
                next_v = policy.value_single(obs[aid] if is_multi else obs)
            advs = [0.0] * len(traj)
            rets = [0.0] * len(traj)
            for t in reversed(range(len(traj))):
                v_t, r_t = traj[t][5], traj[t][6]
                delta = r_t + gamma * next_v - v_t
                gae = delta + gamma * gae_lambda * gae
                advs[t] = gae
                rets[t] = gae + v_t
                next_v = v_t
            for (px, st, d_a, c_a, lp_a, v_a, _), ret, adv in zip(traj, rets, advs):
                if policy.has_pixels and px is not None:
                    buf_px.append(px)
                buf_st.append(st)
                buf_d.append(d_a)
                buf_c.append(c_a)
                buf_lp.append(lp_a)
                buf_val.append(v_a)
                buf_ret.append(ret)
                buf_adv.append(adv)
        if totals:
            ep_returns.append(max(totals) if len(agents) > 1 else totals[0])

    n = len(buf_st)
    if n == 0:
        return {"samples": 0, "updates": 0, "param_delta_l2": 0.0, "returns": ep_returns}

    states = np.stack(buf_st)
    pixels = np.stack(buf_px) if policy.has_pixels and len(buf_px) == n else None
    disc = np.stack(buf_d) if policy.codec.disc_heads else None
    cont = np.stack(buf_c) if policy.codec.cont_dim else None
    old_lp = np.asarray(buf_lp, dtype=np.float32)
    returns_arr = np.asarray(buf_ret, dtype=np.float32)
    adv_arr = np.asarray(buf_adv, dtype=np.float32)
    adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    ref_net = copy.deepcopy(policy.net).eval() if ref_kl > 0.0 else None
    if ref_net is not None:
        for p in ref_net.parameters():
            p.requires_grad_(False)

    policy.net.train()
    rng = np.random.default_rng(0)

    # Optional frozen-actor critic warmup for safe BC -> PPO handoff.
    if critic_warmup_epochs > 0:
        critic_params = list(policy.net.critic.parameters())
        critic_opt = torch.optim.Adam(critic_params, lr=lr * 3.0)
        for p in policy.net.parameters():
            p.requires_grad_(False)
        for p in critic_params:
            p.requires_grad_(True)
        for _ in range(critic_warmup_epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                st_b = torch.from_numpy(states[idx]).to(policy.device)
                px_b = torch.from_numpy(pixels[idx]).to(policy.device) if pixels is not None else None
                ret_b = torch.from_numpy(returns_arr[idx]).to(policy.device)
                _, _, vals = policy.net(px_b, st_b)
                v_loss = nn.functional.mse_loss(vals, ret_b)
                critic_opt.zero_grad()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 0.5)
                critic_opt.step()
        for p in policy.net.parameters():
            p.requires_grad_(True)
        with torch.no_grad():
            st_all = torch.from_numpy(states).to(policy.device)
            px_all = torch.from_numpy(pixels).to(policy.device) if pixels is not None else None
            _, _, warmed_v = policy.net(px_all, st_all)
            adv_arr = returns_arr - warmed_v.cpu().numpy().astype(np.float32)
            adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    opt = torch.optim.Adam(policy.net.parameters(), lr=lr)
    updates = 0
    for _ in range(max(1, epochs)):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            st_b = torch.from_numpy(states[idx]).to(policy.device)
            px_b = torch.from_numpy(pixels[idx]).to(policy.device) if pixels is not None else None
            logits, cont_pred, vals = policy.net(px_b, st_b)
            new_lp = torch.zeros(len(idx), device=policy.device)
            entropy = torch.zeros(len(idx), device=policy.device)
            kl_pen = torch.zeros(len(idx), device=policy.device)
            if ref_net is not None:
                with torch.no_grad():
                    ref_logits, ref_cont, _ = ref_net(px_b, st_b)
            else:
                ref_logits, ref_cont = [], None
            if disc is not None and logits:
                d_b = torch.from_numpy(disc[idx]).to(policy.device)
                for h_i, h_logits in enumerate(logits):
                    dist = torch.distributions.Categorical(logits=h_logits)
                    new_lp = new_lp + dist.log_prob(d_b[:, h_i])
                    entropy = entropy + dist.entropy()
                    if ref_net is not None:
                        ref_dist = torch.distributions.Categorical(logits=ref_logits[h_i])
                        kl_pen = kl_pen + torch.distributions.kl_divergence(dist, ref_dist)
            if cont is not None and cont_pred is not None and policy.net.cont_logstd is not None:
                c_b = torch.from_numpy(cont[idx]).to(policy.device)
                dist_c = torch.distributions.Normal(cont_pred, policy.net.cont_logstd.exp())
                new_lp = new_lp + dist_c.log_prob(c_b).sum(dim=-1)
                entropy = entropy + dist_c.entropy().sum(dim=-1)
                if ref_net is not None and ref_cont is not None and ref_net.cont_logstd is not None:
                    ref_dist_c = torch.distributions.Normal(ref_cont, ref_net.cont_logstd.exp())
                    kl_pen = kl_pen + torch.distributions.kl_divergence(dist_c, ref_dist_c).sum(dim=-1)
            olp_b = torch.from_numpy(old_lp[idx]).to(policy.device)
            adv_b = torch.from_numpy(adv_arr[idx]).to(policy.device)
            ret_b = torch.from_numpy(returns_arr[idx]).to(policy.device)
            ratio = (new_lp - olp_b).exp()
            pg_loss = -torch.min(ratio * adv_b, torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef) * adv_b).mean()
            v_loss = nn.functional.mse_loss(vals, ret_b)
            loss = pg_loss + 0.5 * v_loss - 0.01 * entropy.mean() + ref_kl * kl_pen.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 0.5)
            opt.step()
            updates += 1

    policy.net.eval()
    delta_l2 = float(np.linalg.norm(_param_vec(policy.net) - before))
    return {"samples": n, "updates": updates, "param_delta_l2": round(delta_l2, 6), "returns": ep_returns}


def evaluate_policy(
    env: gym.Env,
    policy: VidyaPolicy,
    *,
    seeds: Sequence[int],
    deterministic: bool = True,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Evaluate `policy` across `seeds` and return per-episode returns and wins."""
    policy.check_env(env)
    agents, _ = single_agent_action_space(env)
    cap = max_steps or getattr(getattr(env.unwrapped, "task", None), "max_steps", None) or 500
    returns: list[float] = []
    wins = 0
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        totals = {a: 0.0 for a in agents}
        won = False
        for _ in range(cap):
            act = policy.act(obs, agents=agents, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(act)
            for aid in agents:
                totals[aid] += float(reward.get(aid, 0.0)) if isinstance(reward, Mapping) else float(reward)
            if isinstance(info, Mapping):
                succ = info.get("success")
                if any(succ.values()) if isinstance(succ, Mapping) else bool(succ):
                    won = True
            if _is_done(terminated, truncated):
                break
        returns.append(max(totals.values()) if len(agents) > 1 else totals[agents[0]])
        wins += int(won)
    return {
        "seeds": list(seeds),
        "returns": [round(r, 4) for r in returns],
        "mean_return": round(float(np.mean(returns)) if returns else 0.0, 4),
        "wins": wins,
        "episodes": len(returns),
    }


def train_smoke(
    env_id: str,
    *,
    teacher: str | None = "auto",
    out_dir: str | Path = "runs/smoke",
    train_seeds: Sequence[int] = (1101, 1102),
    ppo_seeds: Sequence[int] = (1201,),
    val_seeds: Sequence[int] = (6101,),
    eval_seeds: Sequence[int] = (9101,),
    bc_epochs: int = 20,
    ppo_epochs: int = 4,
    speed: float | None = None,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """End-to-end pure-PyTorch BC + PPO + checkpoint reload + held-out 1x eval."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_opts = dict(options or {})
    if speed is not None:
        train_opts["speed"] = speed

    env = make(env_id, **train_opts)
    try:
        obs0, _ = env.reset(seed=int(train_seeds[0]))
        policy = VidyaPolicy.for_env(env, obs0)
        bc_metrics: dict[str, Any] | None = None
        teacher_returns: list[float] = []
        if teacher:
            teacher_fn = load_teacher(teacher, env_id, env)
            samples, teacher_returns = collect_teacher_demos(env, teacher_fn, policy, seeds=train_seeds)
            bc_metrics = train_bc(policy, samples, epochs=bc_epochs)

        ppo_metrics = (
            train_ppo(
                env,
                policy,
                seeds=ppo_seeds,
                epochs=ppo_epochs,
                critic_warmup_epochs=2 if bc_metrics is not None else 0,
                ref_kl=0.02 if bc_metrics is not None else 0.0,
            )
            if ppo_seeds
            else None
        )
        val_metrics = evaluate_policy(env, policy, seeds=val_seeds) if val_seeds else None
        ckpt = policy.save(out / "policy.pt")
    finally:
        env.close()

    eval_opts = {k: v for k, v in (options or {}).items() if k != "speed"}
    eval_opts["speed"] = 1.0
    eval_env = make(env_id, **eval_opts)
    try:
        reloaded = VidyaPolicy.load(ckpt)
        eval_metrics = evaluate_policy(eval_env, reloaded, seeds=eval_seeds) if eval_seeds else None
    finally:
        eval_env.close()

    summary = {
        "environment": env_id,
        "checkpoint": str(ckpt),
        "teacher_returns": [round(r, 4) for r in teacher_returns],
        "bc": bc_metrics,
        "ppo": ppo_metrics,
        "validation": val_metrics,
        "held_out_1x_eval": eval_metrics,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
