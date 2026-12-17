"""Optional Tier-2 Kyutai BeyondPixels native-tick (`C_t = 1`) global state + reward + uncertainty core (~15-35M).

Decoupled architecture (zero train/test noise mismatch + ~8x faster rollout):
  1. Clean causal Transformer trunk over `(s_{0..t}, a_{0..t}^{0..N-1})` with token-level N-agent action
     cross-attention, `_segment_causal_mask`, and rolling KV cache `(kvs, valid_mask)` -> runs ONCE per tick!
  2. Lightweight per-tick AdaRMSNorm ResMLP denoiser head operating on scaled residuals
     `y = delta_scale * (s_{t+1} - s_t)` via `x1`-prediction Rectified Flow (eliminates residual Gaussian
     noise on small-Δs channels while preserving stochastic multi-modal dynamics in 4-8 Euler steps).
  3. Shared `RewardDoneHead` (SymexpTwohot reward + weighted BCE done) and 4-head bootstrap uncertainty
     head reading clean context `h` directly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from vidyagym.train.wm.conditioning import RMSNorm, SinusoidalMLP
from vidyagym.train.wm.core import BaseStateDynamics, StateStep
from vidyagym.train.wm.reward import RewardDoneHead


class _ActionTokenCrossAttn(nn.Module):
    """Losslessly attends from the state query over all `N` per-agent action tokens `(B, L, N, D)`."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        self.q_norm = RMSNorm(self.dim)
        self.kv_norm = RMSNorm(self.dim)
        self.to_q = nn.Linear(self.dim, self.dim, bias=False)
        self.to_kv = nn.Linear(self.dim, 2 * self.dim, bias=False)
        self.to_out = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, x: Tensor, action_tokens: Tensor) -> Tensor:
        # x: (B, L, D), action_tokens: (B, L, N, D) -> (B, L, D)
        b, l_steps, n, d = action_tokens.shape
        q = self.to_q(self.q_norm(x)).view(b * l_steps, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.to_kv(self.kv_norm(action_tokens)).chunk(2, dim=-1)
        k = k.view(b * l_steps, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b * l_steps, n, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(b, l_steps, d))


class _CausalStateBlock(nn.Module):
    """Causal transformer block with AdaLN-Zero, token-level action cross-attn, & episode-aware KV cache."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        hidden = int(self.dim * mlp_ratio)

        self.norm1 = RMSNorm(self.dim)
        self.to_q = nn.Linear(self.dim, self.dim, bias=False)
        self.to_k = nn.Linear(self.dim, self.dim, bias=False)
        self.to_v = nn.Linear(self.dim, self.dim, bias=False)
        self.to_out = nn.Linear(self.dim, self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.act_cross = _ActionTokenCrossAttn(self.dim, n_heads)
        self.act_gate = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.act_gate.weight)
        nn.init.zeros_(self.act_gate.bias)

        self.norm2 = RMSNorm(self.dim)
        self.ffn_in = nn.Linear(self.dim, hidden, bias=False)
        self.ffn_out = nn.Linear(hidden, self.dim, bias=False)

        self.adaln = nn.Linear(self.dim, 6 * self.dim)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(
        self,
        x: Tensor,                   # (B, L, D)
        cond: Tensor,                # (B, L, D)
        action_tokens: Tensor,       # (B, L, N, D)
        *,
        attn_mask: Tensor | None = None,
        past_kv: tuple[Tensor, Tensor] | None = None,
        max_ctx: int = 64,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        b, l_steps, d = x.shape
        s1, sc1, g1, s2, sc2, g2 = self.adaln(F.silu(cond)).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + sc1) + s1
        q = self.q_norm(self.to_q(h).view(b, l_steps, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.to_k(h).view(b, l_steps, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.to_v(h).view(b, l_steps, self.n_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k_all = torch.cat([past_kv[0], k], dim=2)[:, :, -max_ctx:]
            v_all = torch.cat([past_kv[1], v], dim=2)[:, :, -max_ctx:]
        else:
            k_all, v_all = k, v

        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(l_steps > 1 and past_kv is None))
        attn_out = self.to_out(attn_out.transpose(1, 2).reshape(b, l_steps, d))
        x = x + g1 * attn_out

        # Lossless token-level N-agent action cross-attention
        x = x + torch.tanh(self.act_gate(F.silu(cond))) * self.act_cross(x, action_tokens)

        h2 = self.norm2(x) * (1.0 + sc2) + s2
        x = x + g2 * self.ffn_out(F.silu(self.ffn_in(h2)))
        return x, (k_all, v_all)


class _FlowResBlock(nn.Module):
    """Lightweight AdaLN-Zero residual MLP block for per-tick `x1`-prediction Rectified Flow."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = RMSNorm(dim)
        self.adaln = nn.Linear(dim, 3 * dim)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        shift, scale, gate = self.adaln(F.silu(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.fc2(F.silu(self.fc1(h)))


def _segment_causal_mask(done_reset: Tensor) -> Tensor:
    """Build exact `(B, 1, L, L)` bool mask preventing attention across `done == 1` episode boundaries."""
    b, l_steps = done_reset.shape
    device = done_reset.device
    seg = torch.cumsum(done_reset.to(torch.long), dim=1)  # (B, L)
    same_seg = seg.unsqueeze(2) == seg.unsqueeze(1)       # (B, L, L)
    causal = torch.tril(torch.ones(l_steps, l_steps, device=device, dtype=torch.bool)).unsqueeze(0)
    return (same_seg & causal).unsqueeze(1)


class FlowStateDynamics(BaseStateDynamics):
    """Kyutai BeyondPixels-style native-tick (`C_t = 1`) causal flow-matching transformer on `Δstate`.

    - Clean causal context trunk (`_CausalStateBlock` stack with rolling KV cache) runs ONCE per tick
      (zero train/test noise mismatch + ~8x faster rollout).
    - Per-tick lightweight `_FlowResBlock` denoiser predicts clean scaled residuals `y = delta_scale * Δs`
      (`x1`-prediction Rectified Flow) so Euler sampling leaves zero leftover Gaussian noise on tiny `Δs`.
    - Token-level `N`-agent action cross-attention (never sums 10 simultaneous CS2 actions into 1 vector).
    - Exact `done` boundary segment masking in training + `valid_mask` rolling KV cache at rollout.
    - Optional 4-head bootstrap linear head (`<1%` extra params) emitting epistemic `uncertainty: u(s, a)`
      for MOPO pessimism (`r - α u`) and COPlanner optimism (`r + α u`).
    """

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int = 512,
        n_agents: int = 1,
        dim: int = 384,
        depth: int = 6,
        n_heads: int = 6,
        max_ctx: int = 256,
        done_pos_weight: float = 10.0,
        use_uncertainty: bool = True,
        n_uncertainty_heads: int = 4,
        delta_scale: float = 10.0,
        flow_depth: int = 3,
        state_input_noise_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.state_dim = max(int(state_dim), 1)
        self.n_agents = max(int(n_agents), 1)
        self.dim = int(dim)
        self.max_ctx = int(max_ctx)
        self.use_uncertainty = bool(use_uncertainty)
        self.n_uncertainty_heads = max(int(n_uncertainty_heads), 2)
        self.delta_scale = float(delta_scale)
        self.state_input_noise_std = float(state_input_noise_std)

        # 1. Clean causal context trunk: (s_prev, a_tokens, optional dt) -> h_clean + rolling KV cache
        self.state_in = nn.Sequential(nn.Linear(self.state_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.action_proj = nn.Linear(int(action_dim), self.dim) if int(action_dim) != self.dim else nn.Identity()
        self.dt_mlp = SinusoidalMLP(self.dim)
        self.dt_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.dt_proj.weight)
        self.blocks = nn.ModuleList([_CausalStateBlock(self.dim, n_heads) for _ in range(depth)])
        self.out_norm = RMSNorm(self.dim)

        # 2. Fast per-tick x1-prediction Rectified Flow denoiser head on scaled Δs
        self.tau_mlp = SinusoidalMLP(self.dim)
        self.flow_in = nn.Linear(self.state_dim, self.dim)
        self.flow_blocks = nn.ModuleList([_FlowResBlock(self.dim) for _ in range(max(int(flow_depth), 1))])
        self.flow_norm = RMSNorm(self.dim)
        self.x1_head = nn.Linear(self.dim, self.state_dim)
        nn.init.zeros_(self.x1_head.weight)
        nn.init.zeros_(self.x1_head.bias)

        # 3. Shared reward/done + optional 4-head bootstrap uncertainty directly on clean context h
        self.reward_head = RewardDoneHead(
            self.dim,
            temporal_chunk=1,
            n_agents=self.n_agents,
            done_pos_weight=done_pos_weight,
        )
        self.uncertainty_heads = (
            nn.Linear(self.dim, self.n_uncertainty_heads * self.state_dim)
            if self.use_uncertainty
            else None
        )

    def _encode_context(
        self,
        s_prev: Tensor,          # (B, L, D_s)
        action_tokens: Tensor,   # (B, L, N, D_act)
        *,
        dt: Tensor | None = None,  # (B, L) step duration in seconds
        attn_mask: Tensor | None = None,
        past_kvs: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """Run clean causal context trunk ONCE -> `(h_clean (B, L, D), next_kvs)`."""
        x = self.state_in(s_prev)
        a_proj = self.action_proj(action_tokens.to(x.dtype))  # (B, L, N, D)
        cond = a_proj.mean(dim=2)
        if dt is not None:
            log_ratio = torch.log((dt.float().clamp(min=1e-4)) * 60.0).clamp(-4.0, 4.0)
            cond = cond + self.dt_proj(self.dt_mlp(log_ratio)).to(cond.dtype)

        next_kvs: list[tuple[Tensor, Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = blk(x, cond, a_proj, attn_mask=attn_mask, past_kv=pkv, max_ctx=self.max_ctx)
            next_kvs.append(nkv)
        return self.out_norm(x), next_kvs

    def _predict_x1(self, x_tau: Tensor, tau: Tensor, h: Tensor) -> Tensor:
        """Predict clean scaled residual `y = delta_scale * Δs` from noisy `x_tau`, `tau`, & clean `h`."""
        cond = h + self.tau_mlp(tau).to(h.dtype)
        z = self.flow_in(x_tau.to(h.dtype)) + h
        for blk in self.flow_blocks:
            z = blk(z, cond)
        return self.x1_head(self.flow_norm(z))

    def loss(
        self,
        state: Tensor,          # (B, L+1, D_s) or (B, L, D_s)
        action_tokens: Tensor,  # (B, L, N, D_act) outgoing action at state[:, t] causing state[:, t+1]
        reward: Tensor,         # (B, L, N)
        done: Tensor,           # (B, L)
        *,
        valid: Tensor | None = None,  # (B, L) bool/float mask for valid transitions
        dt: Tensor | None = None,     # (B, L) seconds per transition
    ) -> tuple[Tensor, dict[str, float]]:
        if state.shape[1] < 2:
            zero = state.sum() * 0.0
            return zero, {"state_fm": 0.0, "state_reward_ce": 0.0, "state_done_bce": 0.0}

        n_trans = state.shape[1] - 1
        # Align outgoing transitions: action[t] taken at state[t] produces (state[t+1], reward[t], done[t]).
        if action_tokens.shape[1] == n_trans:
            act_in = action_tokens
            rew_in = reward
            done_in = done
            valid_in = valid
            dt_in = dt
        else:
            # Equal-length caller `(B, L, ...)`: drop final slot since there is no state[L] target.
            act_in = action_tokens[:, :n_trans]
            rew_in = reward[:, :n_trans]
            done_in = done[:, :n_trans]
            valid_in = valid[:, :n_trans] if valid is not None else None
            dt_in = dt[:, :n_trans] if dt is not None else None

        done_bool = done_in.to(torch.bool)
        # Segment reset begins at the step *after* a terminal transition (`done_in[:, t-1] == 1`).
        done_reset = torch.cat(
            [torch.zeros(state.shape[0], 1, device=state.device, dtype=torch.bool), done_bool[:, :-1]],
            dim=1,
        )
        attn_mask = _segment_causal_mask(done_reset)

        # Every transition `t -> t+1` inside a single episode is valid unless explicitly masked out
        # (including the terminal transition itself, which carries terminal reward and done=1!).
        # Transitions immediately *after* a terminal step inside concatenated episodes are invalid.
        trans_valid = ~done_reset
        if valid_in is not None:
            trans_valid = trans_valid & valid_in.to(torch.bool)

        s_prev = state[:, :-1]
        if self.training and self.state_input_noise_std > 0.0:
            # Contractive error-recovery training: perturb context state slightly and target
            # the recovery residual `(s_{t+1} - s_in)` so multi-step rollouts self-correct drift.
            s_in = s_prev + torch.randn_like(s_prev) * self.state_input_noise_std
        else:
            s_in = s_prev
        y_gt = (state[:, 1:] - s_in) * self.delta_scale

        # 1. Clean causal trunk (zero noise leakage across time steps!)
        h, _ = self._encode_context(s_in, act_in, dt=dt_in, attn_mask=attn_mask)

        # 2. x1-prediction Rectified Flow on scaled residual y_gt
        eps = torch.randn_like(y_gt)
        tau = torch.rand(s_prev.shape[:2], device=state.device, dtype=torch.float32).to(state.dtype)
        x_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * y_gt
        y_pred = self._predict_x1(x_tau, tau, h)

        sq_err = (y_pred.float() - y_gt.float()).pow(2).mean(dim=-1)  # (B, n_trans)
        denom = trans_valid.float().sum().clamp(min=1.0)
        fm_loss = (sq_err * trans_valid.float()).sum() / denom

        # 3. Masked reward & done on clean context h
        rew_loss, rew_m = self.reward_head.loss(h, rew_in, done_in, mask=trans_valid)

        # 4. 4-head bootstrap ensemble on detached clean h predicting scaled Δs (<1% params)
        unc_loss = torch.tensor(0.0, device=state.device, dtype=torch.float32)
        if self.uncertainty_heads is not None:
            b, l_m1, _ = h.shape
            preds = self.uncertainty_heads(h.detach()).view(b, l_m1, self.n_uncertainty_heads, self.state_dim)
            boot_mask = (torch.rand(b, l_m1, self.n_uncertainty_heads, device=state.device) < 0.5).float()
            boot_mask = boot_mask * trans_valid.unsqueeze(-1).float()
            head_err = (preds.float() - y_gt.float().unsqueeze(2)).pow(2).mean(dim=-1)
            unc_loss = (head_err * boot_mask).sum() / boot_mask.sum().clamp(min=1.0)

        total = fm_loss + 0.5 * rew_loss + 0.1 * unc_loss
        metrics = {
            "state_fm": float(fm_loss.detach().item()),
            "state_reward_ce": rew_m["reward_ce"],
            "state_done_bce": rew_m["done_bce"],
        }
        if self.uncertainty_heads is not None:
            metrics["state_unc_mse"] = float(unc_loss.detach().item())
        return total, metrics

    @torch.no_grad()
    def step(
        self,
        state_prev: Tensor,     # (B, D_s)
        action_tokens: Tensor,  # (B, N, D_act)
        mem: Any = None,
        *,
        steps: int = 8,
        dt: Tensor | None = None,
    ) -> StateStep:
        s_prev = state_prev.unsqueeze(1)          # (B, 1, D_s)
        a_tok = action_tokens.unsqueeze(1)        # (B, 1, N, D_act)
        b = s_prev.shape[0]
        n_steps = max(int(steps), 1)
        euler_dt = 1.0 / float(n_steps)

        past_kvs: list[tuple[Tensor, Tensor]] | None = None
        valid_past: Tensor | None = None
        if mem is not None:
            past_kvs, valid_past = mem

        # Build attention mask over rolling cache so reset rows never attend to zeroed pre-reset slots
        if valid_past is not None:
            cur_valid = torch.ones(b, 1, device=s_prev.device, dtype=torch.bool)
            valid_all = torch.cat([valid_past, cur_valid], dim=1)[:, -self.max_ctx :]
            attn_mask: Tensor | None = valid_all[:, None, None, :]  # (B, 1, 1, ctx)
        else:
            valid_all = torch.ones(b, 1, device=s_prev.device, dtype=torch.bool)
            attn_mask = None

        dt_in = dt.view(b, 1) if dt is not None else None
        # 1. Run deep causal trunk ONCE per tick and commit clean KV directly!
        h_clean, next_kvs = self._encode_context(s_prev, a_tok, dt=dt_in, attn_mask=attn_mask, past_kvs=past_kvs)

        # 2. Run fast per-tick x1-prediction Rectified Flow Euler ODE on cached h_clean
        x = torch.randn_like(s_prev)
        for k in range(n_steps):
            tau_val = k * euler_dt
            tau = torch.full((b, 1), tau_val, device=s_prev.device, dtype=s_prev.dtype)
            y_hat = self._predict_x1(x, tau, h_clean)
            if k < n_steps - 1:
                vel = (y_hat - x) / max(1.0 - tau_val, 0.05)
                x = x + euler_dt * vel
            else:
                # Final step lands directly on clean x1 prediction (zero leftover Gaussian noise!)
                x = y_hat

        s_next = (s_prev + x / self.delta_scale).squeeze(1).clamp(-20.0, 20.0)  # (B, D_s)
        rew, done = self.reward_head.predict(h_clean)
        if rew.ndim == 1:
            rew = rew.unsqueeze(-1)  # (B, 1) when N == 1
        if done.ndim == 2 and done.shape[-1] == 1:
            done = done.squeeze(-1)  # (B,)

        unc: Tensor | None = None
        if self.uncertainty_heads is not None:
            preds = self.uncertainty_heads(h_clean).view(b, self.n_uncertainty_heads, self.state_dim)
            unc = (preds.float() / self.delta_scale).std(dim=1).mean(dim=-1)  # (B,)

        return StateStep(state=s_next, reward=rew, done=done, uncertainty=unc, mem=(next_kvs, valid_all))
