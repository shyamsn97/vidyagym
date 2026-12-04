"""Scripted Teacher demo collection, Filtered Behavioral Cloning, Critic Warmup, and Forward-KL Anchor.

Enables `vidyagym train --teacher auto` (or `--teacher module:fn`) to bootstrap any SB3 policy:
  1. Collect episodes from a deterministic scripted teacher (which may read privileged bridge state
     in `info` / `env.unwrapped`), while recording ONLY the student's legal observations.
  2. Filter to winning / top-return episodes (`bc_top_pct`).
  3. Train the student actor via class-reweighted, masked cross-entropy Behavioral Cloning (BC).
  4. Warm up the critic (frozen actor, Huber loss) so PPO update #1 does not destroy BC weights.
  5. Fine-tune with PPO + optional mode-covering Forward-KL anchor to the BC policy.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.train.extractors import require_train_deps
from vidyagym.train.wrappers import VidyaActionAdapter, VidyaActionMasker


@dataclass
class BCDataset:
    """In-memory filtered demonstration dataset in SB3-adapted observation/action spaces."""

    obs: dict[str, np.ndarray]
    actions: np.ndarray  # (N,) for Discrete or (N, K) for MultiDiscrete
    masks: np.ndarray | None  # (N, total_logits) bool or None
    teacher_mean_return: float
    kept_mean_return: float
    total_episodes: int
    kept_episodes: int
    transitions: int
    action_histogram: dict[str, int]


def _unwrap_action_adapter(env: gym.Env) -> VidyaActionAdapter | None:
    cur: Any = env
    while cur is not None:
        if isinstance(cur, VidyaActionAdapter):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _unwrap_obs_adapter(env: gym.Env) -> Any | None:
    from vidyagym.train.wrappers import VidyaObsAdapter

    cur: Any = env
    while cur is not None:
        if isinstance(cur, VidyaObsAdapter):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _import_attr_from_spec(spec: str) -> Any:
    if ":" in spec:
        target, attr = spec.rsplit(":", 1)
    else:
        target, attr = spec, None

    path = Path(target).expanduser()
    if path.is_file() and path.suffix == ".py":
        mod_name = f"_vidyagym_teacher_{abs(hash(str(path.resolve())))}"
        mspec = importlib.util.spec_from_file_location(mod_name, str(path.resolve()))
        if mspec is None or mspec.loader is None:
            raise ImportError(f"Could not load teacher file {path}")
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)

    if attr:
        return getattr(mod, attr)
    for candidate in ("make_teacher", "Teacher", "act", "teacher"):
        if hasattr(mod, candidate):
            return getattr(mod, candidate)
    raise AttributeError(
        f"Teacher module {target!r} has no make_teacher / Teacher / act / teacher symbol"
    )


def _discover_package_teacher(env_id: str, env: gym.Env | None = None) -> Any:
    """Discover `<pkg>.teacher` from the installed VidyaGym package for `env_id`."""
    plugin_mod = ""
    if env is not None:
        task = getattr(env.unwrapped, "task", None)
        if task is not None:
            plugin_mod = getattr(type(task), "__module__", "")
    if not plugin_mod:
        raise RuntimeError(
            f"Cannot auto-discover teacher for {env_id!r}; pass --teacher module:fn explicitly"
        )
    pkg_root = plugin_mod.rsplit(".", 1)[0] if "." in plugin_mod else plugin_mod
    return _import_attr_from_spec(f"{pkg_root}.teacher")


def load_teacher(spec: str | Callable[..., Any], env_id: str, env: gym.Env) -> Callable[..., Any]:
    """Resolve a teacher spec into a callable `teacher_fn(obs, info, raw_env) -> action`."""
    if callable(spec):
        obj = spec
    elif spec == "auto":
        obj = _discover_package_teacher(env_id, env)
    else:
        try:
            obj = _import_attr_from_spec(spec)
        except Exception:
            from vidyagym.gym.policies.loader import load_policy

            obj = load_policy(spec)

    # Instantiate Teacher class or factory if needed.
    if isinstance(obj, type):
        try:
            instance = obj(env.unwrapped)
        except TypeError:
            instance = obj()
        return _wrap_teacher_instance(instance)

    if callable(obj) and getattr(obj, "__name__", "") == "make_teacher":
        instance = obj(env.unwrapped)
        return _wrap_teacher_instance(instance)

    return _wrap_teacher_instance(obj)


def _wrap_teacher_instance(obj: Any) -> Callable[[Any, dict[str, Any], Any], Any]:
    """Normalize any teacher object/function into `fn(obs, info, raw_env) -> action`."""
    if hasattr(obj, "act") and callable(obj.act):
        act_fn = obj.act
    elif callable(obj):
        act_fn = obj
    else:
        raise TypeError(f"Teacher {obj!r} must be callable or define `.act(...)`")

    import inspect

    try:
        params = list(inspect.signature(act_fn).parameters.values())
        positional = [
            p
            for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        arity = 3 if has_varargs else len(positional)
    except (TypeError, ValueError):
        arity = 3

    def _call(obs: Any, info: dict[str, Any], raw_env: Any) -> Any:
        if arity <= 1:
            return act_fn(obs)
        if arity == 2:
            return act_fn(obs, info)
        return act_fn(obs, info, raw_env)

    # Forward optional reset() hook on stateful teachers.
    if hasattr(obj, "reset") and callable(obj.reset):
        _call.reset = obj.reset  # type: ignore[attr-defined]
    return _call


def collect_teacher_demos(
    env: VidyaActionMasker,
    teacher: Callable[[Any, dict[str, Any], Any], Any],
    *,
    episodes: int = 20,
    seed: int = 1_000,
    top_pct: float = 0.5,
    min_return: float | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> BCDataset:
    """Roll out `teacher` on `env` and keep elite episodes in student observation/action format."""
    log = on_progress or (lambda _m: None)
    adapter = _unwrap_action_adapter(env)
    obs_adapter = _unwrap_obs_adapter(env)
    use_masks = env.has_masking

    ep_records: list[dict[str, Any]] = []
    n_eps = max(1, episodes)
    import time as _time

    for ep in range(n_eps):
        t_ep = _time.monotonic()
        obs, info = env.reset(seed=seed + ep)
        if hasattr(teacher, "reset"):
            try:
                teacher.reset()  # type: ignore[attr-defined]
            except TypeError:
                teacher.reset(info)  # type: ignore[attr-defined]

        ep_obs: list[dict[str, np.ndarray]] = []
        ep_acts: list[Any] = []
        ep_masks: list[np.ndarray] = []
        ep_ret = 0.0
        done = False
        while not done:
            mask = env.action_masks().copy() if use_masks else None
            teacher_obs = (
                getattr(obs_adapter, "_last_raw_obs", obs)
                if obs_adapter is not None
                else obs
            )
            raw_act = teacher(teacher_obs, info if isinstance(info, Mapping) else {}, env.unwrapped)
            sb3_act = adapter.encode_action(raw_act) if adapter is not None else raw_act

            ep_obs.append({k: np.array(v, copy=True) for k, v in obs.items()})
            ep_acts.append(sb3_act)
            if mask is not None:
                ep_masks.append(mask)

            obs, reward, terminated, truncated, info = env.step(sb3_act)
            ep_ret += float(reward)
            done = bool(terminated or truncated)

        ep_records.append(
            {"return": ep_ret, "obs": ep_obs, "actions": ep_acts, "masks": ep_masks}
        )
        log(
            f"[bc] teacher ep {ep + 1}/{n_eps}: return={ep_ret:.3f} "
            f"(steps={len(ep_acts)}, {_time.monotonic() - t_ep:.1f}s)"
        )

    all_returns = [r["return"] for r in ep_records]
    teacher_mean = float(np.mean(all_returns)) if all_returns else 0.0

    # Filter to winning / elite episodes (top_pct and optional min_return).
    ranked = sorted(ep_records, key=lambda r: r["return"], reverse=True)
    keep_n = max(1, int(np.ceil(len(ranked) * float(np.clip(top_pct, 0.05, 1.0)))))
    kept = ranked[:keep_n]
    if min_return is not None:
        above = [r for r in kept if r["return"] >= min_return]
        if above:
            kept = above

    kept_mean = float(np.mean([r["return"] for r in kept])) if kept else 0.0

    obs_keys = list(kept[0]["obs"][0].keys()) if kept and kept[0]["obs"] else []
    merged_obs: dict[str, np.ndarray] = {
        k: np.stack([step_o[k] for ep in kept for step_o in ep["obs"]], axis=0)
        for k in obs_keys
    }
    merged_actions = np.asarray(
        [a for ep in kept for a in ep["actions"]],
        dtype=np.int64,
    )
    merged_masks = (
        np.stack([m for ep in kept for m in ep["masks"]], axis=0)
        if use_masks and any(ep["masks"] for ep in kept)
        else None
    )

    hist: Counter[str] = Counter()
    for a in merged_actions:
        key = str(int(a)) if np.ndim(a) == 0 else ",".join(str(int(x)) for x in a)
        hist[key] += 1
    top_hist = dict(hist.most_common(12))

    log(
        f"[bc] collected {len(ep_records)} teacher episode(s): "
        f"mean_return={teacher_mean:.3f}, kept={len(kept)}/{len(ep_records)} "
        f"(kept_mean={kept_mean:.3f}, transitions={len(merged_actions)})"
    )
    return BCDataset(
        obs=merged_obs,
        actions=merged_actions,
        masks=merged_masks,
        teacher_mean_return=round(teacher_mean, 4),
        kept_mean_return=round(kept_mean, 4),
        total_episodes=len(ep_records),
        kept_episodes=len(kept),
        transitions=int(len(merged_actions)),
        action_histogram=top_hist,
    )


def _policy_action_logits(model: Any, obs_t: dict[str, Any]) -> Any:
    """Extract raw actor action logits tensor `(B, total_logits)` from an SB3 policy."""
    policy = model.policy
    features = policy.extract_features(obs_t, policy.pi_features_extractor)
    latent_pi = policy.mlp_extractor.forward_actor(features)
    return policy.action_net(latent_pi)


def _masked_bc_loss(
    torch: Any,
    logits: Any,
    actions: Any,
    masks: Any | None,
    action_space: gym.Space,
    head_weights: list[Any],
) -> Any:
    F = torch.nn.functional
    if isinstance(action_space, gym.spaces.Discrete):
        lg = logits.float()
        if masks is not None:
            lg = lg.masked_fill(~masks.bool(), -1e9)
        return F.cross_entropy(lg, actions.long(), weight=head_weights[0])

    if isinstance(action_space, gym.spaces.MultiDiscrete):
        nvec = [int(n) for n in action_space.nvec]
        splits = torch.split(logits.float(), nvec, dim=-1)
        mask_splits = (
            torch.split(masks.bool(), nvec, dim=-1) if masks is not None else [None] * len(nvec)
        )
        losses = []
        for idx, (head_lg, m_split) in enumerate(zip(splits, mask_splits)):
            if m_split is not None:
                head_lg = head_lg.masked_fill(~m_split, -1e9)
            losses.append(
                F.cross_entropy(head_lg, actions[:, idx].long(), weight=head_weights[idx])
            )
        return sum(losses) / max(1, len(losses))

    raise ValueError(f"BC supports Discrete and MultiDiscrete action spaces; got {action_space}")


def _compute_head_weights(
    torch: Any,
    actions_np: np.ndarray,
    action_space: gym.Space,
    device: Any,
    power: float = 0.5,
    max_weight: float = 5.0,
) -> list[Any]:
    """Inverse-frequency class weights per head to prevent dominant noop/wait collapse."""
    if isinstance(action_space, gym.spaces.Discrete):
        nvec = [int(action_space.n)]
        cols = [actions_np.reshape(-1)]
    elif isinstance(action_space, gym.spaces.MultiDiscrete):
        nvec = [int(n) for n in action_space.nvec]
        cols = [actions_np[:, i] for i in range(len(nvec))]
    else:
        return []

    weights: list[Any] = []
    for n, col in zip(nvec, cols):
        counts = np.bincount(col.astype(np.int64), minlength=n).astype(np.float32)
        w = np.ones((n,), dtype=np.float32)
        present = counts > 0
        if present.any() and power > 0.0:
            inv = np.power(counts[present], -power)
            inv = inv / max(float(np.mean(inv)), 1e-6)
            w[present] = np.clip(inv, 0.2, max_weight)
        weights.append(torch.as_tensor(w, device=device, dtype=torch.float32))
    return weights


def run_behavioral_cloning(
    model: Any,
    dataset: BCDataset,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    action_weight_power: float = 0.5,
    seed: int = 0,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pretrain `model.policy` actor via masked, class-reweighted Behavioral Cloning."""
    torch, _, _ = require_train_deps()
    log = on_progress or (lambda _m: None)

    n = dataset.transitions
    if n == 0:
        return {"bc_loss": None, "bc_acc": 0.0, "epochs": 0}

    device = model.device
    policy = model.policy
    policy.set_training_mode(True)

    # Optimize actor path (shared or pi extractor + actor MLP + action_net).
    actor_params = list(policy.pi_features_extractor.parameters())
    actor_params += list(policy.mlp_extractor.policy_net.parameters())
    actor_params += list(policy.action_net.parameters())
    # Deduplicate parameter tensors while preserving order.
    seen: set[int] = set()
    unique_params = []
    for p in actor_params:
        if id(p) not in seen and p.requires_grad:
            seen.add(id(p))
            unique_params.append(p)

    optimizer = torch.optim.Adam(unique_params, lr=lr)
    head_weights = _compute_head_weights(
        torch, dataset.actions, model.action_space, device, power=action_weight_power
    )

    rng = np.random.default_rng(seed)
    final_loss = 0.0
    final_acc = 0.0

    for ep in range(max(1, epochs)):
        order = rng.permutation(n)
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0
        for start in range(0, n, max(1, batch_size)):
            idx = order[start : start + batch_size]
            obs_t = {
                k: torch.as_tensor(v[idx], device=device) for k, v in dataset.obs.items()
            }
            act_t = torch.as_tensor(dataset.actions[idx], device=device, dtype=torch.long)
            mask_t = (
                torch.as_tensor(dataset.masks[idx], device=device)
                if dataset.masks is not None
                else None
            )

            logits = _policy_action_logits(model, obs_t)
            loss = _masked_bc_loss(
                torch, logits, act_t, mask_t, model.action_space, head_weights
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unique_params, 1.0)
            optimizer.step()

            bs = len(idx)
            ep_loss += float(loss.item()) * bs
            with torch.no_grad():
                if isinstance(model.action_space, gym.spaces.Discrete):
                    lg = logits.masked_fill(~mask_t.bool(), -1e9) if mask_t is not None else logits
                    pred = lg.argmax(dim=-1)
                    ep_correct += int((pred == act_t).sum().item())
                    ep_total += bs
                elif isinstance(model.action_space, gym.spaces.MultiDiscrete):
                    nvec = [int(x) for x in model.action_space.nvec]
                    splits = torch.split(logits, nvec, dim=-1)
                    m_splits = (
                        torch.split(mask_t.bool(), nvec, dim=-1)
                        if mask_t is not None
                        else [None] * len(nvec)
                    )
                    head_matches = []
                    for i, (h_lg, ms) in enumerate(zip(splits, m_splits)):
                        if ms is not None:
                            h_lg = h_lg.masked_fill(~ms, -1e9)
                        head_matches.append(h_lg.argmax(dim=-1) == act_t[:, i])
                    ep_correct += int(torch.stack(head_matches, dim=0).float().mean(dim=0).sum().item())
                    ep_total += bs

        final_loss = ep_loss / max(1, n)
        final_acc = ep_correct / max(1, ep_total)

    log(f"[bc] finished {epochs} epoch(s): loss={final_loss:.4f}, token_acc={final_acc:.3f}")
    return {"bc_loss": round(final_loss, 5), "bc_acc": round(final_acc, 4), "epochs": epochs}


def run_critic_warmup(
    model: Any,
    env: VidyaActionMasker,
    *,
    algo_name: str = "ppo",
    steps: int = 512,
    lr: float = 3e-4,
    epochs: int = 4,
    batch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    seed: int = 2_000,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Warm up the critic with actor frozen (Huber loss) before unfreezing PPO."""
    torch, _, _ = require_train_deps()
    F = torch.nn.functional
    log = on_progress or (lambda _m: None)
    if steps <= 0:
        return {"warmup_steps": 0, "critic_loss": None}

    device = model.device
    policy = model.policy

    # Collect on-policy rollout under the frozen BC actor.
    obs_list: list[dict[str, np.ndarray]] = []
    rewards = np.zeros((steps,), dtype=np.float32)
    dones = np.zeros((steps,), dtype=np.float32)
    values = np.zeros((steps,), dtype=np.float32)

    obs, _ = env.reset(seed=seed)
    ep_idx = 0
    for t in range(steps):
        obs_list.append({k: np.array(v, copy=True) for k, v in obs.items()})
        with torch.no_grad():
            obs_t = {
                k: torch.as_tensor(v, device=device).unsqueeze(0) for k, v in obs.items()
            }
            val = policy.predict_values(obs_t).squeeze().item()
            values[t] = float(val)
        if algo_name == "maskable_ppo":
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
        else:
            action, _ = model.predict(obs, deterministic=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards[t] = float(reward)
        done = bool(terminated or truncated)
        dones[t] = 1.0 if done else 0.0
        if done:
            ep_idx += 1
            obs, _ = env.reset(seed=seed + ep_idx)

    with torch.no_grad():
        last_obs_t = {
            k: torch.as_tensor(v, device=device).unsqueeze(0) for k, v in obs.items()
        }
        next_val = float(policy.predict_values(last_obs_t).squeeze().item())

    # Compute GAE returns.
    returns = np.zeros((steps,), dtype=np.float32)
    gae = 0.0
    for t in range(steps - 1, -1, -1):
        nv = next_val if t == steps - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nonterm - values[t]
        gae = delta + gamma * gae_lambda * nonterm * gae
        returns[t] = gae + values[t]

    # Train ONLY critic MLP + value_net (leave shared features_extractor & actor untouched!).
    critic_params = list(policy.mlp_extractor.value_net.parameters()) + list(
        policy.value_net.parameters()
    )
    optimizer = torch.optim.Adam(critic_params, lr=lr)

    obs_keys = list(obs_list[0].keys())
    stacked_obs = {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_keys}
    ret_t_all = torch.as_tensor(returns, device=device, dtype=torch.float32)

    rng = np.random.default_rng(seed)
    final_loss = 0.0
    policy.set_training_mode(True)
    for _ in range(max(1, epochs)):
        order = rng.permutation(steps)
        ep_loss = 0.0
        for start in range(0, steps, max(1, batch_size)):
            idx = order[start : start + batch_size]
            obs_t = {k: torch.as_tensor(v[idx], device=device) for k, v in stacked_obs.items()}
            with torch.no_grad():
                vf_feats = policy.extract_features(obs_t, policy.vf_features_extractor)
            latent_vf = policy.mlp_extractor.forward_critic(vf_feats)
            pred_v = policy.value_net(latent_vf).squeeze(-1)
            loss = F.smooth_l1_loss(pred_v, ret_t_all[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
            optimizer.step()
            ep_loss += float(loss.item()) * len(idx)
        final_loss = ep_loss / max(1, steps)

    log(f"[bc] critic warmup ({steps} steps): huber_loss={final_loss:.4f}")
    return {"warmup_steps": steps, "critic_loss": round(final_loss, 5)}


def snapshot_bc_reference(model: Any) -> Any:
    """Return a frozen deep copy of `model.policy` for Forward-KL anchoring during PPO."""
    ref = copy.deepcopy(model.policy)
    ref.set_training_mode(False)
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def apply_forward_kl_step(
    model: Any,
    ref_policy: Any,
    dataset: BCDataset,
    *,
    kl_coef: float = 0.05,
    batch_size: int = 64,
    lr: float = 1e-4,
    rng: np.random.Generator | None = None,
) -> float:
    """One mode-covering Forward-KL anchor step: `KL(pi_ref || pi_cur)` on a batch of BC obs."""
    if kl_coef <= 0.0 or dataset.transitions == 0:
        return 0.0
    torch, _, _ = require_train_deps()
    F = torch.nn.functional

    device = model.device
    gen = rng or np.random.default_rng()
    bs = min(batch_size, dataset.transitions)
    idx = gen.choice(dataset.transitions, size=bs, replace=False)
    obs_t = {k: torch.as_tensor(v[idx], device=device) for k, v in dataset.obs.items()}
    mask_t = (
        torch.as_tensor(dataset.masks[idx], device=device)
        if dataset.masks is not None
        else None
    )

    with torch.no_grad():
        ref_feats = ref_policy.extract_features(obs_t, ref_policy.pi_features_extractor)
        ref_logits = ref_policy.action_net(ref_policy.mlp_extractor.forward_actor(ref_feats)).float()

    cur_logits = _policy_action_logits(model, obs_t).float()

    def _kl_head(r: Any, c: Any, m: Any | None) -> Any:
        if m is not None:
            inv = ~m.bool()
            r = r.masked_fill(inv, -1e9)
            c = c.masked_fill(inv, -1e9)
        log_pr = F.log_softmax(r, dim=-1)
        log_pc = F.log_softmax(c, dim=-1)
        pr = log_pr.exp()
        return (pr * (log_pr.clamp(min=-30.0) - log_pc.clamp(min=-30.0))).sum(dim=-1).clamp(min=0.0).mean()

    if isinstance(model.action_space, gym.spaces.Discrete):
        kl = _kl_head(ref_logits, cur_logits, mask_t)
    elif isinstance(model.action_space, gym.spaces.MultiDiscrete):
        nvec = [int(n) for n in model.action_space.nvec]
        r_splits = torch.split(ref_logits, nvec, dim=-1)
        c_splits = torch.split(cur_logits, nvec, dim=-1)
        m_splits = (
            torch.split(mask_t, nvec, dim=-1) if mask_t is not None else [None] * len(nvec)
        )
        kl = sum(_kl_head(rs, cs, ms) for rs, cs, ms in zip(r_splits, c_splits, m_splits)) / len(nvec)
    else:
        return 0.0

    loss = kl_coef * kl
    model.policy.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
    model.policy.optimizer.step()
    return float(kl.item())


__all__ = [
    "BCDataset",
    "apply_forward_kl_step",
    "collect_teacher_demos",
    "load_teacher",
    "run_behavioral_cloning",
    "run_critic_warmup",
    "snapshot_bc_reference",
]
