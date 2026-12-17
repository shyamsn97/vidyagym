"""Shared conditioning primitives: RMSNorm, sinusoidal MLP, causal shift, WDDQ per-slot ActionEncoder & noisy StateEncoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SinusoidalMLP(nn.Module):
    """Maps scalar noise/flow levels in `[0, 1]` of shape `(...)` -> `(..., dim)`."""

    def __init__(self, dim: int, freq_dim: int | None = None) -> None:
        super().__init__()
        self.dim = int(dim)
        self.freq_dim = int(freq_dim or min(dim, 256))
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        angles = t.float().unsqueeze(-1) * freqs * 1000.0
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.freq_dim:
            emb = F.pad(emb, (0, self.freq_dim - emb.shape[-1]))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def shift_actions_causal(
    disc_action: Tensor,              # (B, T, ...) — supports (B, T, N, C_t, K), (B, T, C_t, K), or (B, L, N, K)
    cont_action: Tensor,              # (B, T, ...)
    has_action: Tensor | None = None,  # (B,) bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Bug Guard 1 — exact causal action shift along the time axis (`dim=1`).

    Given episode-aligned `(obs_t, action_t)` where `action_t` transitions `obs_t -> obs_{t+1}`:
      - Slot `t = 0` receives null incoming action (`valid[:, 0] = False`).
      - Slot `t >= 1` receives `action_{t-1}` (the exact action that produced `obs_t` from `obs_{t-1}`).
    """
    b, t = disc_action.shape[:2]
    if has_action is None:
        has_action = torch.ones(b, device=disc_action.device, dtype=torch.bool)
    if t <= 1:
        return (
            torch.zeros_like(disc_action),
            torch.zeros_like(cont_action),
            torch.zeros(b, t, device=disc_action.device, dtype=torch.bool),
        )

    shifted_d = torch.cat([torch.zeros_like(disc_action[:, :1]), disc_action[:, :-1]], dim=1)
    shifted_c = torch.cat([torch.zeros_like(cont_action[:, :1]), cont_action[:, :-1]], dim=1)
    valid = has_action.view(b, 1).expand(b, t).clone()
    valid[:, 0] = False
    return shifted_d, shifted_c, valid


class ActionEncoder(nn.Module):
    """WDDQ Appendix-B per-slot & multi-agent (`N >= 1`) action encoder.

    - Discrete/binary dims: per-head embedding lookups summed.
    - Continuous dims: rotationally symmetric symlog magnitude + golden-ratio 2D angular
      Fourier features for mouse/look vectors, plus symlog MLP for any extra continuous dims.
    - Multi-agent (`N > 1`): adds learned `agent_embed(i)` per agent slot `0..N-1`.
    - Native-tick encoding (`encode_ticks`): `(B, L, N, K/C)` -> `(B, L, N, D)` lossless tokens
      for `FlowStateDynamics`.
    - Chunked encoding (`forward`): `(B, T, N, C_t, K/C)` -> `(a_tok, a_cond)`:
        * `a_tok`: `(B, T, N, n_action_tokens, D)` appended alongside spatial tokens in Net A & B
        * `a_cond`: `(B, T, N, D)` AdaRMSNorm vector with learned per-slot (`0..C_t-1`) channel weights
    """

    def __init__(
        self,
        *,
        disc_heads: list[int],
        cont_dim: int,
        temporal_chunk: int,
        dim: int,
        n_agents: int = 1,
        n_action_tokens: int = 4,
        n_fourier_freqs: int = 128,
    ) -> None:
        super().__init__()
        self.disc_heads = [int(h) for h in disc_heads]
        self.cont_dim = int(cont_dim)
        self.temporal_chunk = max(int(temporal_chunk), 1)
        self.dim = int(dim)
        self.n_agents = max(int(n_agents), 1)
        self.n_action_tokens = max(int(n_action_tokens), 1)

        self.null_emb = nn.Parameter(torch.randn(1, self.dim) * 0.02)
        self.agent_embed = nn.Embedding(self.n_agents, self.dim) if self.n_agents > 1 else None
        self.disc_embeds = nn.ModuleList([nn.Embedding(max(h, 2), self.dim) for h in self.disc_heads])

        self.n_fourier_freqs = int(n_fourier_freqs)
        self._freqs_2d_cache: Tensor | None = None
        if self.cont_dim >= 2:
            self.cont_2d_proj: nn.Linear | None = nn.Linear(2 * self.n_fourier_freqs, self.dim)
            extra = self.cont_dim - 2
            self.cont_extra_proj: nn.Linear | None = nn.Linear(extra, self.dim) if extra > 0 else None
        elif self.cont_dim == 1:
            self.cont_2d_proj = None
            self.cont_extra_proj = nn.Linear(1, self.dim)
        else:
            self.cont_2d_proj = None
            self.cont_extra_proj = None

        # WDDQ Appendix B: distinct learned per-channel weights for each sub-frame slot 0..C_t-1
        self.slot_ada_weights = nn.Parameter(torch.ones(self.temporal_chunk, self.dim) / float(self.temporal_chunk))
        self.ada_mix = nn.Sequential(nn.Linear(self.dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        self.tok_proj = nn.Linear(self.temporal_chunk * self.dim, self.n_action_tokens * self.dim)

    def _get_freqs_2d(self, device: torch.device) -> Tensor:
        if self._freqs_2d_cache is None or self._freqs_2d_cache.device != device:
            phi = (1.0 + math.sqrt(5.0)) / 2.0
            idx = torch.arange(self.n_fourier_freqs, device=device, dtype=torch.float32)
            omega = 0.2 * (20.0 / 0.2) ** (idx / max(self.n_fourier_freqs - 1, 1))
            theta = idx * (math.pi / phi)
            self._freqs_2d_cache = torch.stack([omega * torch.cos(theta), omega * torch.sin(theta)], dim=-1)
        return self._freqs_2d_cache

    def _embed_raw(self, disc: Tensor, cont: Tensor) -> Tensor:
        # disc: (..., K), cont: (..., C) -> (..., D)
        lead = disc.shape[:-1]
        out = torch.zeros(*lead, self.dim, device=disc.device, dtype=self.null_emb.dtype)
        for k, emb in enumerate(self.disc_embeds):
            idx = disc[..., k].clamp(0, emb.num_embeddings - 1)
            out = out + emb(idx)
        if self.cont_dim >= 2 and self.cont_2d_proj is not None:
            vec2 = cont[..., :2].float()
            mag = torch.linalg.vector_norm(vec2, dim=-1, keepdim=True)
            scaled = vec2 / (mag + 1e-6) * torch.log1p(mag)
            dots = torch.matmul(scaled, self._get_freqs_2d(scaled.device).T)
            feats = torch.cat([torch.sin(dots), torch.cos(dots)], dim=-1).to(out.dtype)
            out = out + self.cont_2d_proj(feats)
            if self.cont_extra_proj is not None:
                extra = cont[..., 2:].float()
                out = out + self.cont_extra_proj((torch.sign(extra) * torch.log1p(extra.abs())).to(out.dtype))
        elif self.cont_dim == 1 and self.cont_extra_proj is not None:
            c1 = cont[..., :1].float()
            out = out + self.cont_extra_proj((torch.sign(c1) * torch.log1p(c1.abs())).to(out.dtype))
        return out

    def _add_agent_embed(self, x: Tensor, agent_dim: int) -> Tensor:
        if self.agent_embed is None:
            return x
        n = x.shape[agent_dim]
        ids = torch.arange(n, device=x.device, dtype=torch.long).clamp(0, self.n_agents - 1)
        ae = self.agent_embed(ids).to(x.dtype)
        shape = [1] * x.ndim
        shape[agent_dim] = n
        shape[-1] = self.dim
        return x + ae.view(*shape)

    def encode_ticks(
        self,
        disc_action: Tensor,              # (B, L, N, K) or (B, N, K)
        cont_action: Tensor,              # (B, L, N, C) or (B, N, C)
        action_valid: Tensor | None = None,  # (B, L) or (B,) bool
    ) -> Tensor:
        """Lossless native-tick per-agent action tokens for `FlowStateDynamics`."""
        squeeze_t = False
        if disc_action.ndim == 3:
            disc_action = disc_action.unsqueeze(1)
            cont_action = cont_action.unsqueeze(1)
            if action_valid is not None and action_valid.ndim == 1:
                action_valid = action_valid.unsqueeze(1)
            squeeze_t = True

        b, l_steps, n = disc_action.shape[:3]
        raw = self._embed_raw(disc_action, cont_action)  # (B, L, N, D)
        null = self.null_emb.view(1, 1, 1, self.dim).expand(b, l_steps, n, -1)
        toks = raw + null if action_valid is None else torch.where(action_valid.view(b, l_steps, 1, 1), raw + null, null)
        toks = self._add_agent_embed(toks, agent_dim=2)
        return toks.squeeze(1) if squeeze_t else toks

    def forward(
        self,
        disc_action: Tensor,              # (B, T, N, C_t, K) or (B, T, C_t, K)
        cont_action: Tensor,              # (B, T, N, C_t, C) or (B, T, C_t, C)
        action_valid: Tensor | None = None,  # (B, T) bool
    ) -> tuple[Tensor, Tensor]:
        """Return `(a_tok: (B, T, N, S_a, D), a_cond: (B, T, N, D))`."""
        if disc_action.ndim == 4:
            disc_action = disc_action.unsqueeze(2)
            cont_action = cont_action.unsqueeze(2)

        b, t, n, ct = disc_action.shape[:4]
        per_slot = self._embed_raw(disc_action, cont_action)  # (B, T, N, C_t, D)

        # AdaRMS vector via learned per-slot channel weights (WDDQ Appendix B)
        w_slot = self.slot_ada_weights[:ct].to(per_slot.dtype).view(1, 1, 1, ct, self.dim)
        ada = self.ada_mix((per_slot * w_slot).sum(dim=3))  # (B, T, N, D)

        # Appended action tokens preserving sub-frame ordering inside the chunk
        if ct < self.temporal_chunk:
            pad = torch.zeros(b, t, n, self.temporal_chunk - ct, self.dim, device=per_slot.device, dtype=per_slot.dtype)
            per_slot_full = torch.cat([per_slot, pad], dim=3)
        else:
            per_slot_full = per_slot[:, :, :, : self.temporal_chunk]
        tok = self.tok_proj(per_slot_full.reshape(b, t, n, self.temporal_chunk * self.dim)).view(
            b, t, n, self.n_action_tokens, self.dim
        )

        null_a = self.null_emb.view(1, 1, 1, self.dim).expand(b, t, n, -1)
        null_t = self.null_emb.view(1, 1, 1, 1, self.dim).expand(b, t, n, self.n_action_tokens, -1)
        if action_valid is None:
            a_cond = ada + null_a
            a_tok = tok + null_t
        else:
            m_a = action_valid.view(b, t, 1, 1)
            m_t = action_valid.view(b, t, 1, 1, 1)
            a_cond = torch.where(m_a, ada + null_a, null_a)
            a_tok = torch.where(m_t, tok + null_t, null_t)

        a_cond = self._add_agent_embed(a_cond, agent_dim=2)
        a_tok = self._add_agent_embed(a_tok, agent_dim=2)
        return a_tok, a_cond


class StateEncoder(nn.Module):
    """Projects stacked `C_t` native-tick global states `(B, T, C_t, D_s)` -> `(B, T, D)`.

    Zero-initialized final projection so state conditioning enters smoothly. Supports Gaussian
    noise + random dropout during training to kill GT -> rollout state exposure bias.
    """

    def __init__(self, state_dim: int, temporal_chunk: int, dim: int) -> None:
        super().__init__()
        self.state_dim = max(int(state_dim), 1)
        self.temporal_chunk = max(int(temporal_chunk), 1)
        self.dim = int(dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim * self.temporal_chunk, self.dim),
            nn.SiLU(),
            RMSNorm(self.dim),
        )
        self.out = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        state: Tensor,  # (B, T, C_t, D_s)
        *,
        noisy: bool = False,
        noise_std: float = 0.05,
        drop_prob: float = 0.15,
    ) -> Tensor:
        b, t, ct = state.shape[:3]
        x = state.to(self.out.weight.dtype)
        if noisy and self.training and noise_std > 0.0:
            x = x + torch.randn_like(x) * float(noise_std)
        if ct < self.temporal_chunk:
            pad = x[:, :, -1:].expand(b, t, self.temporal_chunk - ct, -1)
            x = torch.cat([x, pad], dim=2)
        else:
            x = x[:, :, : self.temporal_chunk]
        out = self.out(self.net(x.reshape(b, t, self.temporal_chunk * self.state_dim)))
        if noisy and self.training and drop_prob > 0.0:
            keep = (torch.rand(b, t, 1, device=out.device) >= float(drop_prob)).to(out.dtype)
            out = out * keep
        return out
