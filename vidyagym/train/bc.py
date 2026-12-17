"""Teacher demonstration collection and pure-PyTorch Behavioral Cloning (1-agent & N-agent)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.train.dataset import PolicySamples, Transition
from vidyagym.train.policy import VidyaPolicy, _require_torch, single_agent_action_space


def _is_done(term: Any, trunc: Any) -> bool:
    t = bool(term["__all__"]) if isinstance(term, Mapping) else bool(term)
    u = bool(trunc["__all__"]) if isinstance(trunc, Mapping) else bool(trunc)
    return t or u


def collect_teacher_demos(
    env: gym.Env,
    teacher_fn: Callable[..., Any],
    policy: VidyaPolicy,
    *,
    seeds: Sequence[int],
    max_steps: int | None = None,
) -> tuple[list[Transition], list[float]]:
    """Roll out `teacher_fn` on `env` across `seeds`, collecting per-agent `(obs, action)` demos."""
    from vidyagym.data.policies import PolicyAdapter

    teacher = PolicyAdapter(teacher_fn, env.unwrapped)
    agents, _ = single_agent_action_space(env)
    cap = max_steps or getattr(getattr(env.unwrapped, "task", None), "max_steps", None) or 500
    samples: list[Transition] = []
    returns: list[float] = []

    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        teacher.reset(obs, info)
        ep_totals = {a: 0.0 for a in agents}
        for _ in range(cap):
            act = teacher.act(obs, info)
            is_multi = isinstance(obs, Mapping) and all(a in obs for a in agents)
            step_records: list[tuple[str, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]] = []
            if is_multi:
                for aid in agents:
                    a_info = info.get(aid) if isinstance(info, Mapping) else None
                    if isinstance(a_info, Mapping) and a_info.get("pixels_live") is False:
                        continue
                    px, st = policy._inputs(obs[aid])
                    a_val = act[aid] if isinstance(act, Mapping) and aid in act else act
                    d_act, c_act = policy.codec.encode(a_val)
                    step_records.append((aid, px, st, d_act, c_act))
            else:
                px, st = policy._inputs(obs)
                d_act, c_act = policy.codec.encode(act)
                step_records.append((agents[0], px, st, d_act, c_act))

            next_obs, reward, terminated, truncated, info = env.step(act)
            done = _is_done(terminated, truncated)
            for aid, px, st, d_act, c_act in step_records:
                r = float(reward.get(aid, 0.0)) if isinstance(reward, Mapping) else float(reward)
                ep_totals[aid] += r
                samples.append(Transition(px, st, d_act, c_act, r, done))
            obs = next_obs
            if done:
                break
        returns.append(max(ep_totals.values()) if len(agents) > 1 else ep_totals[agents[0]])
    return samples, returns


def train_bc(
    policy: VidyaPolicy,
    samples: Sequence[Transition] | PolicySamples,
    *,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit `policy` via cross-entropy (discrete heads) + MSE (continuous heads) on `samples`."""
    if not samples:
        raise ValueError("Cannot train BC on zero demonstration samples")
    torch, nn = _require_torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def minibatches():
        if isinstance(samples, PolicySamples):
            yield from samples.batches(rng, batch_size, policy.pixel_size)
            return
        order = rng.permutation(len(samples))
        for start in range(0, len(samples), batch_size):
            batch = [samples[j] for j in order[start:start + batch_size]]
            pixels = np.stack([s.pixels for s in batch]) if policy.has_pixels else None
            yield (pixels, np.stack([s.state for s in batch]),
                   np.stack([s.disc_action for s in batch]), np.stack([s.cont_action for s in batch]))

    policy.net.train()
    opt = torch.optim.Adam(policy.net.parameters(), lr=lr)
    n = len(samples)
    losses: list[float] = []
    updates = 0

    for _ in range(max(1, epochs)):
        ep_loss = 0.0
        batches = 0
        for pixels, states, disc, cont in minibatches():
            st_b = torch.from_numpy(states).to(policy.device)
            px_b = torch.from_numpy(pixels).to(policy.device) if pixels is not None else None
            logits, cont_pred, _ = policy.net(px_b, st_b)
            loss = torch.zeros((), device=policy.device)
            if disc is not None and logits:
                d_b = torch.from_numpy(disc).to(policy.device)
                for h_i, h_logits in enumerate(logits):
                    loss = loss + nn.functional.cross_entropy(h_logits, d_b[:, h_i])
                loss = loss / len(logits)
            if cont is not None and cont_pred is not None:
                c_b = torch.from_numpy(cont).to(policy.device)
                loss = loss + nn.functional.mse_loss(cont_pred, c_b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            batches += 1
            updates += 1
        losses.append(ep_loss / max(1, batches))

    policy.net.eval()
    return {
        "samples": n,
        "epochs": epochs,
        "updates": updates,
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
    }
