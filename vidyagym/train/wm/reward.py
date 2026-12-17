"""First-class multi-scale reward (`SymexpTwohot`) + imbalance-aware episode termination (`done`) head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from vidyagym.train.wm.conditioning import RMSNorm


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.expm1(x.abs().clamp(max=20.0))


class SymexpTwohot(nn.Module):
    """Scale-invariant 255-bucket two-hot distribution in `symlog` space.

    Handles dense `+0.01` shaping and sparse `+10.0` boss/round clears cleanly without
    MSE gradient explosions.
    """

    def __init__(self, n_bins: int = 255, low: float = -20.0, high: float = 20.0) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.low = float(low)
        self.high = float(high)
        self._bins_cache: Tensor | None = None

    def _get_bins(self, device: torch.device) -> Tensor:
        if self._bins_cache is None or self._bins_cache.device != device:
            self._bins_cache = torch.linspace(self.low, self.high, self.n_bins, device=device, dtype=torch.float32)
        return self._bins_cache

    def encode(self, target: Tensor) -> Tensor:
        y = symlog(target.float()).clamp(self.low, self.high)
        step = (self.high - self.low) / float(self.n_bins - 1)
        pos = (y - self.low) / step
        below = torch.floor(pos).long().clamp(0, self.n_bins - 2)
        above = below + 1
        w_above = (pos - below.float()).clamp(0.0, 1.0)
        w_below = 1.0 - w_above
        out = torch.zeros(*target.shape, self.n_bins, device=target.device, dtype=torch.float32)
        out.scatter_(-1, below.unsqueeze(-1), w_below.unsqueeze(-1))
        out.scatter_(-1, above.unsqueeze(-1), w_above.unsqueeze(-1))
        return out

    def decode(self, logits: Tensor) -> Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        expected_symlog = (probs * self._get_bins(logits.device)).sum(dim=-1)
        return symexp(expected_symlog)

    def cross_entropy(self, logits: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
        twohot = self.encode(target)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        per_elem = -(twohot * log_probs).sum(dim=-1)
        if mask is None:
            return per_elem.mean()
        w = mask.float()
        while w.ndim < per_elem.ndim:
            w = w.unsqueeze(-1)
        w = w.expand_as(per_elem)
        return (per_elem * w).sum() / w.sum().clamp(min=1.0)


class RewardDoneHead(nn.Module):
    """Predicts per-agent rewards (`SymexpTwohot`) and episode termination (`done` BCE).

    Supports both:
      - Native-tick server head (`temporal_chunk=1, n_agents=N`):
        `hidden: (B, L, D)` -> `r_logits: (B, L, N, K)`, `d_logits: (B, L)`.
      - Per-POV chunk head (`temporal_chunk=C_t, n_agents=1`):
        `hidden: (B, T, N, D)` -> `r_logits: (B, T, N, C_t, K)`, `d_logits: (B, T, N, C_t)`
        (or `hidden: (B, T, D)` -> `r_logits: (B, T, C_t, K)`, `d_logits: (B, T, C_t)`).
    """

    def __init__(
        self,
        hidden_dim: int,
        temporal_chunk: int = 4,
        *,
        n_agents: int = 1,
        n_bins: int = 255,
        done_pos_weight: float = 10.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.temporal_chunk = max(int(temporal_chunk), 1)
        self.n_agents = max(int(n_agents), 1)
        self.done_pos_weight = float(done_pos_weight)
        self.norm = RMSNorm(self.hidden_dim)
        self.twohot = SymexpTwohot(n_bins=n_bins, low=-20.0, high=20.0)
        self.reward_proj = nn.Linear(self.hidden_dim, self.n_agents * self.temporal_chunk * int(n_bins))
        self.done_proj = nn.Linear(self.hidden_dim, self.temporal_chunk)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        h = self.norm(hidden)
        lead = h.shape[:-1]
        r_raw = self.reward_proj(h)
        d_raw = self.done_proj(h)
        if self.n_agents > 1 and self.temporal_chunk == 1:
            r_logits = r_raw.view(*lead, self.n_agents, self.twohot.n_bins)
            d_logits = d_raw.squeeze(-1)
        elif self.n_agents > 1:
            r_logits = r_raw.view(*lead, self.n_agents, self.temporal_chunk, self.twohot.n_bins)
            d_logits = d_raw
        else:
            r_logits = r_raw.view(*lead, self.temporal_chunk, self.twohot.n_bins)
            d_logits = d_raw
        return r_logits, d_logits

    def loss(
        self,
        hidden: Tensor,
        reward: Tensor,
        done: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        r_logits, d_logits = self(hidden)
        r_target = reward
        if r_logits.ndim == r_target.ndim:
            # Handle (B, L, 1, K) vs (B, L, 1) when n_agents == 1 and temporal_chunk == 1
            pass
        elif r_logits.ndim == r_target.ndim + 2 and r_logits.shape[-2] == 1:
            r_target = r_target.unsqueeze(-1)
        r_loss = self.twohot.cross_entropy(r_logits, r_target, mask=mask)

        d_target = done.float()
        if hidden.ndim == 4 and d_target.ndim == 3 and d_logits.ndim == 4:
            # Per-POV hidden (B, T, N, D) predicting shared episode done (B, T, C_t): average POV logits
            d_logits = d_logits.mean(dim=-2)
        elif d_logits.ndim == d_target.ndim + 1 and d_logits.shape[-1] == 1:
            d_logits = d_logits.squeeze(-1)

        pos_w = torch.tensor(self.done_pos_weight, device=hidden.device, dtype=torch.float32)
        d_elem = F.binary_cross_entropy_with_logits(
            d_logits.float(), d_target, pos_weight=pos_w, reduction="none"
        )
        if mask is None:
            d_loss = d_elem.mean()
        else:
            w = mask.float()
            while w.ndim < d_elem.ndim:
                w = w.unsqueeze(-1)
            w = w.expand_as(d_elem)
            d_loss = (d_elem * w).sum() / w.sum().clamp(min=1.0)
        total = r_loss + d_loss
        return total, {
            "reward_ce": float(r_loss.detach().item()),
            "done_bce": float(d_loss.detach().item()),
        }

    @torch.no_grad()
    def predict(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        r_logits, d_logits = self(hidden)
        r_pred = self.twohot.decode(r_logits)
        d_prob = torch.sigmoid(d_logits.float())
        if hidden.ndim == 3 and hidden.shape[1] == 1:
            r_pred = r_pred.squeeze(1)
            d_prob = d_prob.squeeze(1)
        elif hidden.ndim == 4 and hidden.shape[1] == 1:
            r_pred = r_pred.squeeze(1)
            d_prob = d_prob.squeeze(1).mean(dim=1)
        if self.temporal_chunk == 1 and self.n_agents == 1 and d_prob.ndim > 1 and d_prob.shape[-1] == 1:
            d_prob = d_prob.squeeze(-1)
        return r_pred, d_prob
