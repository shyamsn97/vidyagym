"""Clean-room MIT PyTorch implementation of Waypoint-1.5-1B-360P + LoRA + Kyutai SCWM state dynamics.

Backbone weights: `Overworld/Waypoint-1.5-1B-360P` (Apache-2.0, 100k hrs PC gameplay, 360p, 4-step distilled).
Video codec:      `Overworld-Models/taehv1_5` / `madebyollin/taehv` (MIT, ~800 FPS live decode).
Per-game tuning:  Mergeable LoRA + zero-init game action residual + zero-init Kyutai SCWM state conditioning
                  + standalone native-tick `FlowStateDynamics` (`state`, `reward`, `done`, `uncertainty`).

This module implements the transformer architecture from the published Waypoint-1.5 technical report
(`arXiv:2609.37107`) cleanly from scratch under MIT without importing any GPL code.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import PretrainedConfig

from vidyagym.train.wm.codecs import TAEHVCodec, build_codec
from vidyagym.train.wm.conditioning import ActionEncoder, RMSNorm
from vidyagym.train.wm.core import BaseCodec, BaseWorldModel, WorldMemory, WorldStep
from vidyagym.train.wm.reward import RewardDoneHead
from vidyagym.train.wm.state_wm import FlowStateDynamics

# Standard Windows Virtual-Key indices mapped inside Waypoint-1.5's 259-dim controller vector:
# col 0 = mouse_dx, col 1 = mouse_dy, cols 2..257 = VK buttons [0..255], col 258 = scroll.
VK_CODES: dict[str, int] = {
    "mouse_left": 1,
    "mouse_right": 2,
    "mouse_middle": 4,
    "tab": 9,
    "enter": 13,
    "shift": 16,
    "ctrl": 17,
    "alt": 18,
    "esc": 27,
    "space": 32,
    "left": 37,
    "up": 38,
    "right": 39,
    "down": 40,
    **{str(d): ord(str(d)) for d in range(10)},
    **{ch: ord(ch.upper()) for ch in "abcdefghijklmnopqrstuvwxyz"},
}

# Default RoR2 11-button mapping (WASD + Jump + Sprint) -> Windows VK codes
DEFAULT_ROR2_VK_MAP: dict[int, int] = {
    0: VK_CODES["w"],
    1: VK_CODES["s"],
    2: VK_CODES["a"],
    3: VK_CODES["d"],
    4: VK_CODES["space"],
    5: VK_CODES["ctrl"],
    6: VK_CODES["e"],
    9: VK_CODES["shift"],
    10: VK_CODES["r"],
}

WAYPOINT_15_SIGMAS: tuple[float, ...] = (1.0, 0.9, 0.75, 0.3, 0.0)


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameterless RMSNorm (matches Waypoint-1.5 QK-norm, block norm, and out_norm)."""
    in_dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(in_dtype)


class LoRALinear(nn.Module):
    """Mergeable low-rank adapter wrapping a frozen `nn.Linear` (zero overhead after `merge()`)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.merged = False
        self.disabled = False

        for p in self.base.parameters():
            p.requires_grad_(False)

        self.lora_a = nn.Parameter(torch.empty(self.r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged or self.disabled or self.r <= 0:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged or self.r <= 0:
            return
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged or self.r <= 0:
            return
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.sub_(delta.to(self.base.weight.dtype))
        self.merged = False


class WaypointConfig(PretrainedConfig):
    """HuggingFace config for VidyaGym's Waypoint-1.5 + LoRA + Kyutai SCWM world model."""

    model_type = "vidyagym_waypoint"

    def __init__(
        self,
        *,
        # Pretrained Apache-2.0 backbone & MIT codec
        # Note: Waypoint-1.5-1B-360P natively operates on 256x512 -> 16x32 TAEHV1.5 latents -> 8x16 = 128 tokens/frame
        # (arXiv:2609.37107 Table 1 & Overworld/Waypoint-1.5-1B-360P/config.yaml).
        base_model_id: str = "Overworld/Waypoint-1.5-1B-360P",
        base_model_revision: str | None = None,
        codec_type: str = "taehv1_5",
        codec_revision: str | None = None,
        predict_decode_tail: bool = False,  # Opt in for adapters trained with a decoder flush target.
        frame_hw: tuple[int, int] | list[int] = (256, 512),
        temporal_chunk: int = 4,
        video_fps: float = 60.0,
        decision_hz: float = 15.0,
        latent_channels: int = 32,
        patch_size: int = 2,
        # Waypoint-1.5-1B-360P DiT geometry
        d_model: int = 2048,
        n_layers: int = 24,
        n_heads: int = 32,
        n_kv_heads: int = 16,
        head_dim: int = 64,
        mlp_ratio: int = 4,
        noise_embed_dim: int = 512,
        ctrl_dim: int = 259,
        ctrl_conditioning_period: int = 3,
        local_window: int = 16,
        global_window: int = 128,
        global_pinned_dilation: int = 8,
        global_attn_period: int = 4,
        global_attn_offset: int = -1,
        n_frames: int = 512,
        scheduler_sigmas: Sequence[float] = WAYPOINT_15_SIGMAS,
        # Clean-room convention switches (verified in Gate 1 zero-shot test)
        noise_scale: float = 1000.0,
        adaln_order: str = "scale_shift_gate",  # or "shift_scale_gate"
        prediction_type: str = "velocity",      # "velocity" (v = noise - x0) or "x0"
        # LoRA adapter settings (keep `dit_mlp` frozen to preserve 4-step DMD sharpness!)
        lora_r: int = 8,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        lora_targets: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "fc1_c",
            "fc1_x",
        ),
        # Game environment & Kyutai SCWM state dynamics settings
        env_id: str = "",
        disc_heads: Sequence[int] = (),
        disc_names: Sequence[str] | None = None,
        cont_dim: int = 0,
        cont_names: Sequence[str] | None = None,
        state_dim: int = 0,
        n_agents: int = 1,
        agent_ids: Sequence[str] = ("agent_0",),
        use_state_dynamics: bool = True,
        reward_head_type: str = "state",        # "none" | "state" | "video"
        state_d_model: int = 384,
        state_layers: int = 6,
        state_heads: int = 6,
        state_max_ctx: int = 256,
        state_dropout: float = 0.15,
        state_noise_std: float = 0.05,
        sf_rollout_steps: int = 6,
        ctx_noise_max: float = 0.0,
        train_mode: str = "pso",               # "pso" (ICLR 2025 + ADM) | "l1" (legacy regression)
        pso_beta: float = 2.0,
        adv_weight: float = 0.05,
        vk_button_map: dict[str, int] | dict[int, int] | None = None,
        mouse_cont_indices: tuple[int, int] | list[int] | None = None,
        mouse_scale: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_id = str(base_model_id)
        self.base_model_revision = str(base_model_revision) if base_model_revision else None
        self.codec_type = str(codec_type)
        self.codec_revision = str(codec_revision) if codec_revision else None
        self.predict_decode_tail = bool(predict_decode_tail)
        self.frame_hw = [int(frame_hw[0]), int(frame_hw[1])]
        self.temporal_chunk = max(int(temporal_chunk), 1)
        self.video_fps = float(video_fps)
        self.decision_hz = float(decision_hz)
        self.latent_channels = int(latent_channels)
        self.patch_size = int(patch_size)

        # Compute spatial token grid for TAEHV (16x spatial) or state_only
        if self.codec_type == "state_only":
            self.grid_hw = [1, 8]
        else:
            stride = 16 * self.patch_size
            h_pad = ((self.frame_hw[0] + stride - 1) // stride) * stride
            w_pad = ((self.frame_hw[1] + stride - 1) // stride) * stride
            self.grid_hw = [h_pad // stride, w_pad // stride]
        self.tokens_per_frame = self.grid_hw[0] * self.grid_hw[1]

        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.mlp_ratio = int(mlp_ratio)
        self.noise_embed_dim = int(noise_embed_dim)
        self.ctrl_dim = int(ctrl_dim)
        self.ctrl_conditioning_period = int(ctrl_conditioning_period)
        self.local_window = int(local_window)
        self.global_window = int(global_window)
        self.global_pinned_dilation = int(global_pinned_dilation)
        self.global_attn_period = int(global_attn_period)
        self.global_attn_offset = int(global_attn_offset)
        self.n_frames = int(n_frames)
        self.scheduler_sigmas = [float(s) for s in scheduler_sigmas]
        self.noise_scale = float(noise_scale)
        self.adaln_order = str(adaln_order)
        self.prediction_type = str(prediction_type)

        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_targets = list(lora_targets)

        self.env_id = str(env_id)
        self.disc_heads = [int(h) for h in disc_heads]
        self.disc_names = [str(n) for n in disc_names] if disc_names is not None else None
        self.cont_dim = int(cont_dim)
        self.cont_names = [str(n) for n in cont_names] if cont_names is not None else None
        self.state_dim = int(state_dim)
        self.n_agents = max(int(n_agents), 1)
        self.agent_ids = list(agent_ids) if agent_ids else [f"agent_{i}" for i in range(self.n_agents)]
        self.use_state_dynamics = bool(use_state_dynamics and self.state_dim > 0)
        if reward_head_type not in ("none", "state", "video"):
            raise ValueError(f"Unsupported reward_head_type {reward_head_type!r}; choose from ('none', 'state', 'video')")
        self.reward_head_type = str(reward_head_type)
        self.state_d_model = int(state_d_model)
        self.state_layers = int(state_layers)
        self.state_heads = int(state_heads)
        self.state_max_ctx = int(state_max_ctx)
        self.state_dropout = float(state_dropout)
        self.state_noise_std = float(state_noise_std)
        self.sf_rollout_steps = max(int(sf_rollout_steps), 1)
        self.ctx_noise_max = max(float(ctx_noise_max), 0.0)
        if train_mode not in ("pso", "l1"):
            raise ValueError(f"Unsupported train_mode {train_mode!r}; choose from ('pso', 'l1')")
        self.train_mode = str(train_mode)
        self.pso_beta = max(float(pso_beta), 0.1)
        self.adv_weight = max(float(adv_weight), 0.0)
        self.vk_button_map = (
            {str(k): int(v) for k, v in vk_button_map.items()} if vk_button_map is not None else None
        )
        self.mouse_cont_indices = (
            [int(mouse_cont_indices[0]), int(mouse_cont_indices[1])] if mouse_cont_indices is not None else None
        )
        self.mouse_scale = float(mouse_scale)


def tiny_waypoint_config(**overrides: Any) -> WaypointConfig:
    """Fast CPU unit-test configuration matching all architectural mechanics of Waypoint-1.5."""
    defaults: dict[str, Any] = {
        "base_model_id": "",
        "codec_type": "state_only",
        "frame_hw": (64, 128),
        "temporal_chunk": 1,
        "latent_channels": 8,
        "patch_size": 1,
        "d_model": 64,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "mlp_ratio": 2,
        "noise_embed_dim": 32,
        "ctrl_dim": 259,
        "ctrl_conditioning_period": 2,
        "local_window": 4,
        "global_window": 8,
        "global_pinned_dilation": 2,
        "global_attn_period": 2,
        "global_attn_offset": -1,
        "n_frames": 32,
        "lora_r": 4,
        "lora_alpha": 4.0,
        "disc_heads": [2, 2, 2],
        "cont_dim": 2,
        "state_dim": 8,
        "use_state_dynamics": True,
        "state_d_model": 32,
        "state_layers": 2,
        "state_heads": 4,
    }
    defaults.update(overrides)
    return WaypointConfig(**defaults)


# ---------------------------------------------------------------------------
# Waypoint-1.5 Clean-Room MIT DiT Building Blocks
# ---------------------------------------------------------------------------


def _sinusoidal_embedding_1d(dim: int, x: Tensor) -> Tensor:
    """Standard 1D Fourier embedding `(...,) -> (..., dim)` (`sin/cos` pairs scaled by sqrt(2), base 10000)."""
    half = dim // 2
    freqs = torch.logspace(0.0, -1.0, steps=half, base=10000.0, device=x.device, dtype=torch.float32)
    angles = x.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1) * math.sqrt(2.0)


class _TwoLayerMLP(nn.Module):
    """Bias-free 2-layer SiLU MLP matching `denoise_step_emb.mlp` and `ctrl_emb.mlp` keys."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class _DenoiseStepEmbedder(nn.Module):
    def __init__(self, embed_dim: int, d_model: int, noise_scale: float = 1000.0) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.noise_scale = float(noise_scale)
        self.mlp = _TwoLayerMLP(self.embed_dim, d_model * 4, d_model)

    def forward(self, sigma: Tensor) -> Tensor:
        # sigma: (B, T) in [0, 1] -> (B, T, D); compute Fourier features + MLP in fp32 for exact precision
        out_dtype = self.mlp.fc1.weight.dtype
        with torch.autocast(device_type=sigma.device.type, enabled=False):
            emb = _sinusoidal_embedding_1d(self.embed_dim, sigma.float() * self.noise_scale)
            h = F.linear(emb, self.mlp.fc1.weight.float())
            out = F.linear(F.silu(h), self.mlp.fc2.weight.float())
        return out.to(out_dtype)


class _CtrlEmbedder(nn.Module):
    def __init__(self, ctrl_dim: int, d_model: int) -> None:
        super().__init__()
        self.mlp = _TwoLayerMLP(ctrl_dim, d_model * 4, d_model)

    def forward(self, ctrl: Tensor) -> Tensor:
        return self.mlp(ctrl.to(self.mlp.fc1.weight.dtype))


class _CtrlCFG(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.null_emb = nn.Parameter(torch.zeros(1, 1, d_model))


class _OutNorm(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 2 * d_model, bias=False)

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        # x: (B, T, S, D), t_emb: (B, T, D)
        a, b = self.fc(F.silu(t_emb)).chunk(2, dim=-1)
        scale, shift = a.unsqueeze(2), b.unsqueeze(2)
        return _rms_norm(x) * (1.0 + scale) + shift


class _AdaLNCondHead(nn.Module):
    """Wan-style AdaLN head: per-layer `bias_in` + shared 3-way `cond_proj` (`0, 1, 2`)."""

    def __init__(
        self,
        d_model: int,
        shared_proj: nn.ModuleList | None = None,
        order: str = "scale_shift_gate",
    ) -> None:
        super().__init__()
        self.order = str(order)
        self.bias_in = nn.Parameter(torch.zeros(d_model))
        if shared_proj is not None:
            self.cond_proj = shared_proj
        else:
            self.cond_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(3)])

    def forward(self, t_emb: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # t_emb: (B, T, D) -> (scale, shift, gate) each (B, T, 1, D)
        c = F.silu(t_emb + self.bias_in)
        p0 = self.cond_proj[0](c).unsqueeze(2)
        p1 = self.cond_proj[1](c).unsqueeze(2)
        p2 = self.cond_proj[2](c).unsqueeze(2)
        if self.order == "shift_scale_gate":
            return p1, p0, p2
        return p0, p1, p2


class _MLPFusion(nn.Module):
    """Additive controller injection (`x + fc2(SiLU(fc1_x(rms_norm(x)) + fc1_c(rms_norm(c))))`)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc1_x = nn.Linear(d_model, d_model, bias=False)
        self.fc1_c = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        # x: (B, T, S, D), c: (B, T, D)
        h = self.fc1_x(_rms_norm(x)) + self.fc1_c(_rms_norm(c)).unsqueeze(2)
        return x + self.fc2(F.silu(h))


class _DiTMLP(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = d_model * mlp_ratio
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class _OrthoRoPE(nn.Module):
    """3D axial OrthoRoPE matching `arXiv:2609.37107` §2.5 (x, y Nyquist-scaled in [-1,1] + temporal base 10000)."""

    def __init__(self, head_dim: int, grid_hw: tuple[int, int], nyquist_frac: float = 0.8) -> None:
        super().__init__()
        if head_dim % 8 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 8")
        self.head_dim = int(head_dim)
        self.h, self.w = int(grid_hw[0]), int(grid_hw[1])

        # Allocate head_dim/8 pairs each to x and y, and head_dim/4 pairs to t (8 + 8 + 16 = 32 pairs for hd=64)
        self.n_xy = self.head_dim // 8
        self.n_t = self.head_dim // 4

        max_freq = max(min(self.h, self.w) * float(nyquist_frac), 2.0)
        n_unique = (self.n_xy + 1) // 2
        xy_freqs = (torch.linspace(1.0, max_freq / 2.0, n_unique, dtype=torch.float32) * math.pi).repeat_interleave(2)[
            : self.n_xy
        ]
        t_inv = (1.0 / (10000.0 ** (torch.arange(0, self.n_t, 2, dtype=torch.float32) / max(self.n_t, 1)))).repeat_interleave(2)[
            : self.n_t
        ]

        self.register_buffer("xy_freqs", xy_freqs, persistent=False)
        self.register_buffer("t_inv", t_inv, persistent=False)

        ys = (2.0 * torch.arange(self.h, dtype=torch.float32) + 1.0) / max(self.h, 1) - 1.0
        xs = (2.0 * torch.arange(self.w, dtype=torch.float32) + 1.0) / max(self.w, 1) - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("gy_flat", gy.reshape(-1), persistent=False)  # (S,)
        self.register_buffer("gx_flat", gx.reshape(-1), persistent=False)  # (S,)

    def _angles(self, t_pos: Tensor) -> tuple[Tensor, Tensor]:
        # t_pos: (T,) float32 -> cos, sin: (1, 1, T*S, head_dim/2)
        t_len = t_pos.shape[0]
        s_len = self.gy_flat.shape[0]
        x_ang = (self.gx_flat.unsqueeze(-1) * self.xy_freqs).unsqueeze(0).expand(t_len, s_len, self.n_xy)
        y_ang = (self.gy_flat.unsqueeze(-1) * self.xy_freqs).unsqueeze(0).expand(t_len, s_len, self.n_xy)
        t_ang = (t_pos.float().unsqueeze(-1) * self.t_inv).unsqueeze(1).expand(t_len, s_len, self.n_t)
        ang = torch.cat([x_ang, y_ang, t_ang], dim=-1).reshape(1, 1, t_len * s_len, -1)
        return torch.cos(ang), torch.sin(ang)

    def apply(self, x: Tensor, t_pos: Tensor) -> Tensor:
        # x: (B, H, T*S, head_dim)
        cos, sin = self._angles(t_pos)
        xf = x.float()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        return torch.cat([y1, y2], dim=-1).to(x.dtype)


def _build_frame_causal_mask(
    t_q: int,
    t_kv: int,
    tokens_per_frame: int,
    *,
    is_global: bool,
    local_window: int,
    global_window: int,
    global_pinned_dilation: int,
    device: torch.device,
    t_offset: int = 0,
) -> Tensor:
    """Build `(1, 1, t_q * S, t_kv * S)` boolean attention mask (`True` = attend)."""
    q_idx = torch.arange(t_offset, t_offset + t_q, device=device).unsqueeze(1)  # (t_q, 1)
    k_idx = torch.arange(0, t_kv, device=device).unsqueeze(0)  # (1, t_kv)
    causal = k_idx <= q_idx
    in_local = (q_idx - k_idx) < local_window
    if is_global:
        in_global = ((q_idx - k_idx) < global_window) & ((k_idx % max(global_pinned_dilation, 1)) == 0)
        frame_mask = causal & (in_local | in_global)
    else:
        frame_mask = causal & in_local

    # Expand frame-level mask to token-level (tokens within same frame attend bidirectionally)
    s = tokens_per_frame
    return (
        frame_mask.unsqueeze(1)
        .unsqueeze(3)
        .expand(t_q, s, t_kv, s)
        .reshape(1, 1, t_q * s, t_kv * s)
    )


class _WaypointAttention(nn.Module):
    """GQA 32Q/16KV causal frame-level attention with QK-RMSNorm, OrthoRoPE, and `v_lamb` value residual."""

    def __init__(self, cfg: WaypointConfig, *, is_global: bool) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.is_global = bool(is_global)
        self.local_window = cfg.local_window
        self.global_window = cfg.global_window
        self.global_pinned_dilation = cfg.global_pinned_dilation

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(q_dim, cfg.d_model, bias=False)
        self.v_lamb = nn.Parameter(torch.tensor(0.5))

    def _compact_kv(
        self,
        k_norm: Tensor,
        v_all: Tensor,
        pos_all: Tensor,
        s: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sink-preserving O(1) KV compaction matching Waypoint's local + pinned-dilation attention.

        - Local layers keep the most recent `local_window` frames.
        - Global layers keep:
            1) Frame `0` (attention sink — anchors palette/HUD/lighting across infinite rollouts),
            2) Recent dense `local_window` frames (`cur_f - pos < local_window`),
            3) Up to `max_pinned = global_window // global_pinned_dilation` most recent sparse
               pinned frames (`pos % global_pinned_dilation == 0`).
        Every retained slot is attended to (zero wasted masked KV tokens in VRAM or SDPA).
        """
        n_frames = int(pos_all.shape[0])
        if n_frames <= self.local_window:
            return k_norm, v_all, pos_all

        if not self.is_global:
            keep_idx = torch.arange(n_frames - self.local_window, n_frames, device=pos_all.device)
        else:
            cur_f = int(pos_all[-1].item())
            dilation = max(self.global_pinned_dilation, 1)
            is_sink = pos_all == 0
            is_local = (cur_f - pos_all) < self.local_window
            is_pinned = ((pos_all % dilation) == 0) & (~is_sink) & (~is_local)
            pinned_indices = torch.nonzero(is_pinned, as_tuple=False).flatten()
            max_pinned = max(self.global_window // dilation, 1)
            if pinned_indices.numel() > max_pinned:
                pinned_indices = pinned_indices[-max_pinned:]
            keep_mask = is_sink | is_local
            if pinned_indices.numel() > 0:
                keep_mask = keep_mask.clone()
                keep_mask[pinned_indices] = True
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).flatten()

        if keep_idx.numel() == n_frames:
            return k_norm, v_all, pos_all

        b, h, _, d_h = k_norm.shape
        k_c = k_norm.view(b, h, n_frames, s, d_h).index_select(2, keep_idx).reshape(b, h, -1, d_h)
        v_c = v_all.view(b, h, n_frames, s, d_h).index_select(2, keep_idx).reshape(b, h, -1, d_h)
        p_c = pos_all.index_select(0, keep_idx)
        return k_c, v_c, p_c

    def forward(
        self,
        x: Tensor,  # (B, T, S, D)
        rope: _OrthoRoPE,
        t_pos: Tensor,  # (T,)
        v0: Tensor | None,
        *,
        attn_mask: Tensor | None = None,
        past_kv: tuple[Tensor, ...] | None = None,
        commit_kv: bool = False,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, ...] | None]:
        b, t, s, d = x.shape
        x_flat = x.reshape(b, t * s, d)

        q = self.q_proj(x_flat).view(b, t * s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_flat).view(b, t * s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_flat).view(b, t * s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q_rot = rope.apply(_rms_norm(q), t_pos)
        k_norm = _rms_norm(k)

        v_raw = v
        if v0 is not None:
            lam = self.v_lamb.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        use_kv_cache = (past_kv is not None) or commit_kv
        if use_kv_cache:
            t_pos_int = t_pos.to(dtype=torch.long)
            if past_kv is not None:
                if len(past_kv) == 3:
                    pk_norm, pv, p_pos = past_kv[0], past_kv[1], past_kv[2]
                else:
                    # Legacy 2-tuple fallback (reconstruct contiguous indices)
                    pk_norm, pv = past_kv[0], past_kv[1]
                    n_prev = pk_norm.shape[2] // s
                    p_pos = torch.arange(
                        int(t_pos_int[0].item()) - n_prev, int(t_pos_int[0].item()), device=x.device, dtype=torch.long
                    )
                k_norm_all = torch.cat([pk_norm, k_norm], dim=2)
                v_all = torch.cat([pv, v], dim=2)
                pos_all = torch.cat([p_pos, t_pos_int], dim=0)
            else:
                k_norm_all, v_all, pos_all = k_norm, v, t_pos_int

            if past_kv is not None:
                # Autoregressive step (`t == 1`, `attn_mask is None`): compact BEFORE SDPA for O(1) FLOPs
                k_norm_all, v_all, pos_all = self._compact_kv(k_norm_all, v_all, pos_all, s)
                next_kv: tuple[Tensor, ...] | None = (k_norm_all, v_all, pos_all) if commit_kv else past_kv
            else:
                # Multi-frame prefill (`past_kv is None`, `attn_mask` matches full `t`): compact only saved cache
                next_kv = self._compact_kv(k_norm_all, v_all, pos_all, s) if commit_kv else None

            # Clamp relative temporal distance to [0, max_window - 1] so sink/pinned RoPE never goes OOD
            cur_f = int(t_pos_int[-1].item())
            max_dist = self.global_window if self.is_global else self.local_window
            pos_eff = torch.clamp(pos_all, min=cur_f - (max_dist - 1))
            k_all = rope.apply(k_norm_all, pos_eff)
        else:
            k_all = rope.apply(k_norm, t_pos)
            v_all = v
            next_kv = None

        if self.n_rep > 1:
            k_rep = k_all.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        out = F.scaled_dot_product_attention(q_rot, k_rep, v_rep, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, t, s, d)
        return self.out_proj(out), v_raw, next_kv


class _WaypointBlock(nn.Module):
    def __init__(
        self,
        cfg: WaypointConfig,
        layer_idx: int,
        *,
        shared_attn_proj: nn.ModuleList | None = None,
        shared_mlp_proj: nn.ModuleList | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        is_global = ((layer_idx - cfg.global_attn_offset) % max(cfg.global_attn_period, 1)) == 0
        self.attn_cond_head = _AdaLNCondHead(cfg.d_model, shared_proj=shared_attn_proj, order=cfg.adaln_order)
        self.attn = _WaypointAttention(cfg, is_global=is_global)
        self.has_ctrl = (layer_idx % max(cfg.ctrl_conditioning_period, 1)) == 0
        if self.has_ctrl:
            self.ctrl_mlpfusion = _MLPFusion(cfg.d_model)
        self.mlp_cond_head = _AdaLNCondHead(cfg.d_model, shared_proj=shared_mlp_proj, order=cfg.adaln_order)
        self.dit_mlp = _DiTMLP(cfg.d_model, mlp_ratio=cfg.mlp_ratio)

    def forward(
        self,
        x: Tensor,
        t_emb: Tensor,
        c_emb: Tensor | None,
        rope: _OrthoRoPE,
        t_pos: Tensor,
        v0: Tensor | None,
        *,
        attn_mask: Tensor | None = None,
        past_kv: tuple[Tensor, Tensor] | None = None,
        commit_kv: bool = False,
        state_residual: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]:
        scale1, shift1, gate1 = self.attn_cond_head(t_emb)
        h = _rms_norm(x) * (1.0 + scale1) + shift1
        attn_out, v_raw, next_kv = self.attn(
            h, rope, t_pos, v0, attn_mask=attn_mask, past_kv=past_kv, commit_kv=commit_kv
        )
        x = x + gate1 * attn_out

        if self.has_ctrl and c_emb is not None:
            x = self.ctrl_mlpfusion(x, c_emb)
            if state_residual is not None:
                x = x + state_residual

        scale2, shift2, gate2 = self.mlp_cond_head(t_emb)
        h2 = _rms_norm(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.dit_mlp(h2)
        return x, v_raw, next_kv


class _TransformerContainer(nn.Module):
    """Wrapper matching `transformer.blocks.{i}.*` key hierarchy in `model.safetensors`."""

    def __init__(self, cfg: WaypointConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _WaypointBlock(cfg, i, shared_attn_proj=None, shared_mlp_proj=None)
                for i in range(cfg.n_layers)
            ]
        )


class Waypoint15DiT(nn.Module):
    """Clean-room MIT PyTorch Waypoint-1.5-1B-360P DiT matching all 393 Apache-2.0 safetensors keys."""

    def __init__(self, cfg: WaypointConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patchify = nn.Conv2d(
            cfg.latent_channels,
            cfg.d_model,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=False,
        )
        self.unpatchify = nn.ConvTranspose2d(
            cfg.d_model,
            cfg.latent_channels,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=True,
        )
        self.denoise_step_emb = _DenoiseStepEmbedder(cfg.noise_embed_dim, cfg.d_model, cfg.noise_scale)
        self.ctrl_emb = _CtrlEmbedder(cfg.ctrl_dim, cfg.d_model)
        self.ctrl_cfg = _CtrlCFG(cfg.d_model)
        self.transformer = _TransformerContainer(cfg)
        self.out_norm = _OutNorm(cfg.d_model)
        self.rope = _OrthoRoPE(cfg.head_dim, tuple(cfg.grid_hw))
        self.gradient_checkpointing = False

    def forward_latents(
        self,
        z: Tensor,  # (B, T, C_lat, H_l, W_l)
        sigma: Tensor,  # (B, T)
        *,
        ctrl_vec: Tensor | None = None,  # (B, T, 259)
        ctrl_residual: Tensor | None = None,  # (B, T, D) zero-init game action residual
        state_residuals: list[Tensor] | None = None,  # per ctrl-block (B, T, 1, D)
        past_kvs: list[tuple[Tensor, Tensor] | None] | None = None,
        t_offset: int = 0,
        commit_kv: bool = False,
        attn_masks: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor] | None] | None]:
        b, t, c, h_l, w_l = z.shape
        w_dtype = self.patchify.weight.dtype
        x = self.patchify(z.reshape(b * t, c, h_l, w_l).to(w_dtype))
        _, d, h_g, w_g = x.shape
        s = h_g * w_g
        x = x.flatten(2).transpose(1, 2).reshape(b, t, s, d)

        t_emb = self.denoise_step_emb(sigma)
        if ctrl_vec is not None:
            c_emb = self.ctrl_emb(ctrl_vec)
        else:
            c_emb = self.ctrl_cfg.null_emb.to(w_dtype).expand(b, t, -1)
        if ctrl_residual is not None:
            c_emb = c_emb + ctrl_residual.to(c_emb.dtype)

        t_pos = torch.arange(t_offset, t_offset + t, device=z.device, dtype=torch.float32)

        if attn_masks is not None:
            local_mask, global_mask = attn_masks
        elif past_kvs is None:
            local_mask = _build_frame_causal_mask(
                t, t, s,
                is_global=False,
                local_window=self.cfg.local_window,
                global_window=self.cfg.global_window,
                global_pinned_dilation=self.cfg.global_pinned_dilation,
                device=z.device,
                t_offset=t_offset,
            )
            global_mask = _build_frame_causal_mask(
                t, t, s,
                is_global=True,
                local_window=self.cfg.local_window,
                global_window=self.cfg.global_window,
                global_pinned_dilation=self.cfg.global_pinned_dilation,
                device=z.device,
                t_offset=t_offset,
            )
        else:
            local_mask = None
            global_mask = None

        v0: Tensor | None = None
        next_kvs: list[tuple[Tensor, Tensor] | None] = []
        ctrl_idx = 0

        for i, blk in enumerate(self.transformer.blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            mask = (global_mask if blk.attn.is_global else local_mask) if pkv is None else None
            s_res = None
            if blk.has_ctrl:
                if state_residuals is not None and ctrl_idx < len(state_residuals):
                    s_res = state_residuals[ctrl_idx].to(x.dtype)
                ctrl_idx += 1

            if self.gradient_checkpointing and self.training and past_kvs is None:
                def _run_blk(
                    _x: Tensor,
                    _t_emb: Tensor,
                    _c_emb: Tensor,
                    _v0: Tensor | None,
                    _s_res: Tensor | None,
                    _blk: _WaypointBlock = blk,
                    _mask: Tensor | None = mask,
                ) -> tuple[Tensor, Tensor]:
                    xo, vr, _ = _blk(
                        _x, _t_emb, _c_emb, self.rope, t_pos, _v0,
                        attn_mask=_mask, past_kv=None, commit_kv=False, state_residual=_s_res,
                    )
                    return xo, vr

                x, v_raw = grad_checkpoint(_run_blk, x, t_emb, c_emb, v0, s_res, use_reentrant=False)
                nkv = None
            else:
                x, v_raw, nkv = blk(
                    x, t_emb, c_emb, self.rope, t_pos, v0,
                    attn_mask=mask, past_kv=pkv, commit_kv=commit_kv, state_residual=s_res,
                )

            if i == 0:
                v0 = v_raw
            next_kvs.append(nkv)

        x = F.silu(self.out_norm(x, t_emb))
        out = self.unpatchify(x.transpose(2, 3).reshape(b * t, d, h_g, w_g)).reshape(b, t, c, h_l, w_l)
        return out, (next_kvs if (commit_kv or past_kvs is not None) else None)

    def extract_features(
        self,
        z: Tensor,  # (B, T, C_lat, H_l, W_l)
        sigma: Tensor,  # (B, T)
        layer_indices: Sequence[int],
        *,
        ctrl_vec: Tensor | None = None,
    ) -> list[Tensor]:
        """Extract intermediate DiT features `(B, D, T, H_g, W_g)` for ADM latent discriminator."""
        b, t, c, h_l, w_l = z.shape
        w_dtype = self.patchify.weight.dtype
        x = self.patchify(z.reshape(b * t, c, h_l, w_l).to(w_dtype))
        _, d, h_g, w_g = x.shape
        s = h_g * w_g
        x = x.flatten(2).transpose(1, 2).reshape(b, t, s, d)

        t_emb = self.denoise_step_emb(sigma)
        if ctrl_vec is not None:
            c_emb = self.ctrl_emb(ctrl_vec)
        else:
            c_emb = self.ctrl_cfg.null_emb.to(w_dtype).expand(b, t, -1)

        t_pos = torch.arange(0, t, device=z.device, dtype=torch.float32)
        local_mask = _build_frame_causal_mask(
            t, t, s,
            is_global=False,
            local_window=self.cfg.local_window,
            global_window=self.cfg.global_window,
            global_pinned_dilation=self.cfg.global_pinned_dilation,
            device=z.device,
            t_offset=0,
        )
        global_mask = _build_frame_causal_mask(
            t, t, s,
            is_global=True,
            local_window=self.cfg.local_window,
            global_window=self.cfg.global_window,
            global_pinned_dilation=self.cfg.global_pinned_dilation,
            device=z.device,
            t_offset=0,
        )

        target_set = set(int(i) for i in layer_indices)
        max_layer = max(target_set) if target_set else -1
        feats: list[Tensor] = []
        v0: Tensor | None = None

        for i, blk in enumerate(self.transformer.blocks):
            if i > max_layer:
                break
            mask = global_mask if blk.attn.is_global else local_mask
            if self.gradient_checkpointing and x.requires_grad:
                def _run_blk(
                    _x: Tensor,
                    _t_emb: Tensor,
                    _c_emb: Tensor,
                    _v0: Tensor | None,
                    _blk: _WaypointBlock = blk,
                    _mask: Tensor = mask,
                ) -> tuple[Tensor, Tensor]:
                    # Keep LoRA disabled inside recomputation too (backward runs after outer disable_lora exits!)
                    with disable_lora(_blk):
                        xo, vr, _ = _blk(
                            _x, _t_emb, _c_emb, self.rope, t_pos, _v0,
                            attn_mask=_mask, past_kv=None, commit_kv=False, state_residual=None,
                        )
                    return xo, vr

                x, v_raw = grad_checkpoint(_run_blk, x, t_emb, c_emb, v0, use_reentrant=False)
            else:
                x, v_raw, _ = blk(
                    x, t_emb, c_emb, self.rope, t_pos, v0,
                    attn_mask=mask, past_kv=None, commit_kv=False, state_residual=None,
                )
            if i == 0:
                v0 = v_raw
            if i in target_set:
                # (B, T, S, D) -> (B, D, T, H_g, W_g)
                feats.append(x.permute(0, 3, 1, 2).contiguous().view(b, d, t, h_g, w_g))
        return feats


# ---------------------------------------------------------------------------
# VidyaGym Action Mapper & Zero-Init Kyutai State Conditioning Adapter
# ---------------------------------------------------------------------------


class _GameActionAdapter(nn.Module):
    """Maps any VidyaGym `(disc, cont)` onto Waypoint-1.5's 259-dim VK+mouse + zero-init residual."""

    def __init__(self, cfg: WaypointConfig) -> None:
        super().__init__()
        self.ctrl_dim = cfg.ctrl_dim
        self.disc_heads = list(cfg.disc_heads)
        self.cont_dim = int(cfg.cont_dim)
        self.mouse_scale = float(cfg.mouse_scale)
        # Learnable per-axis mouse sensitivity calibrated during LoRA fine-tuning
        self.mouse_scale_xy = nn.Parameter(
            torch.tensor([float(cfg.mouse_scale), float(cfg.mouse_scale)], dtype=torch.float32)
        )

        vk_map: dict[int, int] = {}
        if cfg.vk_button_map is not None:
            vk_map = {int(k): int(v) for k, v in cfg.vk_button_map.items()}
        elif cfg.disc_names:
            # Universal semantic mapping across ALL VidyaGym games (no per-game hardcoding)
            for idx, raw_name in enumerate(cfg.disc_names):
                key = str(raw_name).lower().split(".")[-1].split("[")[0]
                if key in VK_CODES:
                    vk_map[idx] = VK_CODES[key]
        elif "ror2" in cfg.env_id.lower() and len(self.disc_heads) == 11:
            vk_map = dict(DEFAULT_ROR2_VK_MAP)
        self.vk_map = vk_map

        self.scroll_idx: int | None = None
        if cfg.mouse_cont_indices is not None:
            self.mouse_idx: tuple[int, int] | None = (
                int(cfg.mouse_cont_indices[0]),
                int(cfg.mouse_cont_indices[1]),
            )
        elif cfg.cont_names:
            norm_names = [str(n).lower().split(".")[-1].split("[")[0] for n in cfg.cont_names]
            mx = next((i for i, n in enumerate(norm_names) if n in ("yaw", "mouse_dx", "look_x", "aim_x")), None)
            my = next((i for i, n in enumerate(norm_names) if n in ("pitch", "mouse_dy", "look_y", "aim_y")), None)
            self.scroll_idx = next((i for i, n in enumerate(norm_names) if n == "scroll"), None)
            self.mouse_idx = (mx, my) if (mx is not None and my is not None) else (
                (0, 1) if self.cont_dim >= 2 else None
            )
        elif self.cont_dim >= 2:
            self.mouse_idx = (0, 1)
        else:
            self.mouse_idx = None

        # Universal zero-init residual into d_model so ANY game's actions adapt smoothly during LoRA
        self.enc = ActionEncoder(
            disc_heads=self.disc_heads,
            cont_dim=self.cont_dim,
            temporal_chunk=1,
            dim=256,
            n_agents=1,
        )
        self.to_ctrl = nn.Linear(256, cfg.d_model, bias=False)
        nn.init.zeros_(self.to_ctrl.weight)

    def build_ctrl_vec(self, disc: Tensor, cont: Tensor, *, use_base_scale: bool = False) -> Tensor:
        """Convert `(B, T, K)` / `(B, T, C)` (averaged over chunk if 4D) -> `(B, T, 259)`."""
        # Accept (B, T, C_t, K) or (B, T, K)
        if disc.ndim == 4:
            disc_f = (disc > 0).float().mean(dim=2)
        else:
            disc_f = (disc > 0).float()
        if cont.ndim == 4:
            cont_f = cont.float().sum(dim=2)
        else:
            cont_f = cont.float()

        b, t = disc_f.shape[0], disc_f.shape[1]
        ctrl = torch.zeros(b, t, self.ctrl_dim, device=disc.device, dtype=torch.float32)
        if self.mouse_idx is not None and cont_f.shape[-1] > max(self.mouse_idx):
            if use_base_scale:
                ctrl[..., 0] = cont_f[..., self.mouse_idx[0]] * self.mouse_scale
                ctrl[..., 1] = cont_f[..., self.mouse_idx[1]] * self.mouse_scale
            else:
                scale_xy = self.mouse_scale_xy.to(device=cont_f.device, dtype=torch.float32)
                ctrl[..., 0] = cont_f[..., self.mouse_idx[0]] * scale_xy[0]
                ctrl[..., 1] = cont_f[..., self.mouse_idx[1]] * scale_xy[1]
        if self.scroll_idx is not None and cont_f.shape[-1] > self.scroll_idx and self.ctrl_dim > 258:
            ctrl[..., 258] = cont_f[..., self.scroll_idx]
        for btn_i, vk in self.vk_map.items():
            if btn_i < disc_f.shape[-1] and 0 <= vk < 256:
                ctrl[..., 2 + vk] = disc_f[..., btn_i]
        return ctrl

    def build_action_features(self, disc: Tensor, cont: Tensor) -> Tensor:
        """Return `(B, T, 256)` action feature tensor shared by `to_ctrl` and `video_reward_head`."""
        if disc.ndim == 4:
            b, t, ct, k = disc.shape
            c = cont.shape[-1]
            tok = self.enc._embed_raw(disc.reshape(b * t * ct, k), cont.reshape(b * t * ct, c))
            tok = tok.view(b, t, ct, -1).mean(dim=2)
        else:
            b, t, k = disc.shape
            c = cont.shape[-1]
            tok = self.enc._embed_raw(disc.reshape(b * t, k), cont.reshape(b * t, c)).view(b, t, -1)
        return F.silu(tok)

    def build_residual(self, disc: Tensor, cont: Tensor) -> Tensor:
        return self.to_ctrl(self.build_action_features(disc, cont))


class _ZeroInitDtAdapter(nn.Module):
    """Zero-init chunk-duration adapter conditioned on `log(dt_chunk / (4/60))` (exact 0 at init)."""

    NATIVE_CHUNK_S: float = 4.0 / 60.0

    def __init__(self, d_model: int, embed_dim: int = 128) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, self.embed_dim)
        self.fc2 = nn.Linear(self.embed_dim, int(d_model), bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, dt_chunk: Tensor | None) -> Tensor | None:
        if dt_chunk is None:
            return None
        # dt_chunk: (B, T) in seconds -> (B, T, d_model)
        log_ratio = torch.log(dt_chunk.float().clamp(min=1e-4) / self.NATIVE_CHUNK_S).clamp(-4.0, 4.0)
        emb = _sinusoidal_embedding_1d(self.embed_dim, log_ratio)
        return self.fc2(F.silu(self.fc1(emb.to(self.fc1.weight.dtype))))


class _VideoRewardHead(nn.Module):
    """Predicts per-tick reward & termination directly from clean TAEHV latents + action features."""

    def __init__(self, cfg: WaypointConfig, *, action_feat_dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = int(cfg.latent_channels) * 2 + int(action_feat_dim)
        self.proj = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = RewardDoneHead(
            hidden_dim,
            temporal_chunk=cfg.temporal_chunk,
            n_agents=cfg.n_agents,
        )

    def _encode(self, z_grid: Tensor, act_feat: Tensor) -> Tensor:
        # z_grid: (B, T, C, H, W), act_feat: (B, T, 256) -> (B, T, hidden_dim)
        z_f = z_grid.float()
        mean = z_f.mean(dim=(-2, -1))
        std = z_f.std(dim=(-2, -1), unbiased=False)
        feat = torch.cat([mean, std, act_feat.float()], dim=-1).to(self.proj[1].weight.dtype)
        return self.proj(feat)

    def loss(
        self,
        z_grid: Tensor,
        act_feat: Tensor,
        reward: Tensor,
        done: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        h = self._encode(z_grid, act_feat)
        return self.head.loss(h, reward, done, mask=mask)

    @torch.no_grad()
    def predict(self, z_grid: Tensor, act_feat: Tensor) -> tuple[Tensor, Tensor]:
        h = self._encode(z_grid, act_feat)
        r_pred, d_prob = self.head.predict(h)
        # Normalize shapes to (B, N, C_t) and (B, C_t)
        if r_pred.ndim == 2:
            r_pred = r_pred.unsqueeze(1)
        if d_prob.ndim == 1:
            d_prob = d_prob.unsqueeze(-1)
        return r_pred, d_prob


class _ZeroInitStateAdapter(nn.Module):
    """Kyutai SCWM zero-init state residual injected into Waypoint's `i % 3 == 0` blocks."""

    def __init__(self, cfg: WaypointConfig) -> None:
        super().__init__()
        n_ctrl_blocks = sum(1 for i in range(cfg.n_layers) if (i % max(cfg.ctrl_conditioning_period, 1)) == 0)
        in_dim = cfg.state_dim * cfg.temporal_chunk
        hidden = min(512, cfg.d_model)
        self.norm = RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.projs = nn.ModuleList([nn.Linear(hidden, cfg.d_model, bias=False) for _ in range(n_ctrl_blocks)])
        for p in self.projs:
            nn.init.zeros_(p.weight)
        self.dropout_p = float(cfg.state_dropout)
        self.noise_std = float(cfg.state_noise_std)

    def forward(self, state_chunk: Tensor | None, *, training: bool = False) -> list[Tensor] | None:
        # state_chunk: (B, T, C_t, D_s) -> list of (B, T, 1, D)
        if state_chunk is None:
            return None
        b, t = state_chunk.shape[0], state_chunk.shape[1]
        x = state_chunk.reshape(b, t, -1).float()
        if training:
            if self.noise_std > 0.0:
                x = x + torch.randn_like(x) * self.noise_std
            if self.dropout_p > 0.0:
                keep = (torch.rand(b, 1, 1, device=x.device) >= self.dropout_p).float()
                x = x * keep
        h = F.silu(self.fc1(self.norm(x)))
        return [proj(h).unsqueeze(2) for proj in self.projs]


# ---------------------------------------------------------------------------
# LoRA Injection Utilities
# ---------------------------------------------------------------------------


def apply_lora(module: nn.Module, *, r: int, alpha: float, dropout: float, targets: Sequence[str]) -> int:
    """Wrap matching `nn.Linear` leaves inside `module` with `LoRALinear`. Returns count wrapped."""
    if r <= 0:
        return 0
    target_set = set(targets)
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_set:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            count += 1
        elif not isinstance(child, LoRALinear):
            count += apply_lora(child, r=r, alpha=alpha, dropout=dropout, targets=targets)
    return count


def merge_lora(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.merge()


def unmerge_lora(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.unmerge()


@contextmanager
def disable_lora(module: nn.Module) -> Iterator[None]:
    """Temporarily evaluate the exact frozen base model without LoRA deltas (zero extra VRAM)."""
    loras = [m for m in module.modules() if isinstance(m, LoRALinear)]
    prev = [m.disabled for m in loras]
    for m in loras:
        m.disabled = True
    try:
        yield
    finally:
        for m, p in zip(loras, prev, strict=True):
            m.disabled = p


class _LatentDiscHead3D(nn.Module):
    """Lightweight 3D bottleneck discriminator head over one frozen DiT block's `(B, D, T, H, W)` features."""

    def __init__(self, in_dim: int, mid_dim: int = 192) -> None:
        super().__init__()
        c1 = min(int(mid_dim), max(in_dim, 32))
        c2 = max(c1 // 2, 16)
        g1 = 16 if c1 % 16 == 0 else (8 if c1 % 8 == 0 else 1)
        g2 = 16 if c2 % 16 == 0 else (8 if c2 % 8 == 0 else 1)
        self.net = nn.Sequential(
            nn.Conv3d(in_dim, c1, kernel_size=1, bias=False),
            nn.GroupNorm(g1, c1),
            nn.SiLU(inplace=True),
            nn.Conv3d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(g1, c1),
            nn.SiLU(inplace=True),
            nn.Conv3d(c1, c2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False),
            nn.GroupNorm(g2, c2),
            nn.SiLU(inplace=True),
            nn.Conv3d(c2, 1, kernel_size=1, bias=True),
        )

    def forward(self, feat: Tensor) -> Tensor:
        # feat: (B, D, T, H, W) -> per-sample scalar logit (B,)
        out = self.net(feat.float())
        return out.mean(dim=(1, 2, 3, 4))


class _LatentFeatureDiscriminator(nn.Module):
    """ADM (ICCV 2025, arXiv:2507.18569) training-only 3D multi-scale latent feature discriminator.

    Reuses the frozen Waypoint-1.5 DiT backbone (`disable_lora`) so zero duplicate backbone weights
    are allocated in VRAM. Directly penalizes high-frequency blur / grey-fog drift on self-rollouts.
    """

    def __init__(self, cfg: WaypointConfig, *, mid_dim: int = 192) -> None:
        super().__init__()
        n_layers = int(cfg.n_layers)
        if n_layers >= 16:
            # 4 evenly-spaced deep/mid blocks (e.g. [5, 11, 17, 23] for 24-layer Waypoint-1.5)
            step = max(n_layers // 4, 1)
            indices = [min(step * (k + 1) - 1, n_layers - 1) for k in range(4)]
        else:
            indices = sorted({max(0, n_layers // 2 - 1), n_layers - 1})
        self.layer_indices: list[int] = sorted(set(indices))
        self.heads = nn.ModuleList([_LatentDiscHead3D(cfg.d_model, mid_dim=mid_dim) for _ in self.layer_indices])

    def forward(self, feats: list[Tensor]) -> Tensor:
        # Average logits across all multi-scale DiT heads -> (B,)
        logits = [head(f) for head, f in zip(self.heads, feats, strict=True)]
        return torch.stack(logits, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Top-Level `WaypointWorldModel(BaseWorldModel)`
# ---------------------------------------------------------------------------


class WaypointWorldModel(BaseWorldModel):
    """VidyaGym world model: Apache-2.0 Waypoint-1.5 + MIT TAEHV 1.5 + LoRA + Kyutai SCWM state dynamics."""

    config_class = WaypointConfig

    def __init__(
        self,
        config: WaypointConfig,
        *,
        codec: BaseCodec | None = None,
        load_codec: bool = False,
        load_base: bool = False,
    ) -> None:
        super().__init__(config)
        self.dit = Waypoint15DiT(config)
        # Freeze entire base DiT before attaching LoRA
        for p in self.dit.parameters():
            p.requires_grad_(False)
        self.lora_count = apply_lora(
            self.dit,
            r=config.lora_r,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
            targets=config.lora_targets,
        )

        # Lightweight trainable game adapters
        self.action_adapter = _GameActionAdapter(config)
        self.dt_adapter = _ZeroInitDtAdapter(config.d_model)
        self.state_adapter = _ZeroInitStateAdapter(config) if config.state_dim > 0 else None
        self.video_reward_head = _VideoRewardHead(config) if config.reward_head_type == "video" else None

        # Optional native-tick (C_t = 1) Kyutai SCWM state + reward + done simulator (~15M)
        self.state_action_encoder: ActionEncoder | None = None
        self.state_dynamics: FlowStateDynamics | None = None
        if config.use_state_dynamics:
            self.state_action_encoder = ActionEncoder(
                disc_heads=config.disc_heads,
                cont_dim=config.cont_dim,
                temporal_chunk=1,
                dim=config.state_d_model,
                n_agents=config.n_agents,
            )
            self.state_dynamics = FlowStateDynamics(
                state_dim=config.state_dim,
                action_dim=config.state_d_model,
                dim=config.state_d_model,
                depth=config.state_layers,
                n_heads=config.state_heads,
                n_agents=config.n_agents,
                max_ctx=config.state_max_ctx,
                state_input_noise_std=config.state_noise_std,
            )

        # Cached state normalization stats for runtime denorm/norm
        s_dim = max(config.state_dim, 1)
        self.register_buffer("state_mean", torch.zeros(s_dim), persistent=True)
        self.register_buffer("state_std", torch.ones(s_dim), persistent=True)

        self._codec: BaseCodec | None = None
        if codec is not None:
            self.attach_codec(codec)
        elif load_codec:
            self.attach_codec(self._build_default_codec())

        if load_base and config.base_model_id:
            self.load_base_weights(config.base_model_id)

    def _build_default_codec(self) -> BaseCodec:
        return build_codec(
            self.config.codec_type,
            frame_hw=tuple(self.config.frame_hw),
            patch_size=self.config.patch_size,
            state_dim=max(self.config.state_dim, 1),
            state_tokens=self.config.tokens_per_frame,
            revision=self.config.codec_revision,
        )

    def attach_codec(self, codec: BaseCodec) -> None:
        for p in codec.parameters():
            p.requires_grad_(False)
        self._codec = codec.eval()

    @property
    def codec(self) -> BaseCodec:
        if self._codec is None:
            self.attach_codec(self._build_default_codec())
        assert self._codec is not None
        return self._codec

    def load_base_weights(self, repo_or_path: str | os.PathLike[str] | None = None) -> tuple[list[str], list[str]]:
        """Load Apache-2.0 `Overworld/Waypoint-1.5-1B-360P/model.safetensors` into the clean-room DiT."""
        from safetensors.torch import load_file

        src = str(repo_or_path or self.config.base_model_id)
        p = Path(src)
        if p.is_file():
            weights_path = p
        elif (p / "model.safetensors").is_file():
            weights_path = p / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            weights_path = Path(
                hf_hub_download(
                    repo_id=src,
                    filename="model.safetensors",
                    revision=self.config.base_model_revision,
                )
            )

        raw = load_file(str(weights_path), device="cpu")
        # Map base linear keys onto `.base.weight` whenever wrapped by LoRALinear
        dit_keys = set(self.dit.state_dict().keys())
        remapped: dict[str, Tensor] = {}
        for k, v in raw.items():
            if k in dit_keys:
                remapped[k] = v
            elif k.endswith(".weight"):
                wrapped = k[: -len(".weight")] + ".base.weight"
                if wrapped in dit_keys:
                    remapped[wrapped] = v
                else:
                    remapped[k] = v
            else:
                remapped[k] = v

        res = self.dit.load_state_dict(remapped, strict=False)
        # Filter out expected LoRA parameters from missing keys
        missing_base = [k for k in res.missing_keys if not (k.endswith(".lora_a") or k.endswith(".lora_b"))]
        unexpected = list(res.unexpected_keys)
        if missing_base or unexpected:
            raise RuntimeError(
                f"Waypoint-1.5 weight load mismatch! missing_base={missing_base[:8]} unexpected={unexpected[:8]}"
            )
        return missing_base, unexpected

    def adapter_state_dict(self) -> dict[str, Tensor]:
        """Return ONLY trainable adapter + state dynamics + reward head + stats weights (~40-60 MB)."""
        out: dict[str, Tensor] = {}
        for k, v in self.state_dict().items():
            if (
                ".lora_a" in k
                or ".lora_b" in k
                or k.startswith("action_adapter.")
                or k.startswith("dt_adapter.")
                or k.startswith("state_adapter.")
                or k.startswith("video_reward_head.")
                or k.startswith("state_action_encoder.")
                or k.startswith("state_dynamics.")
                or k in ("state_mean", "state_std")
            ):
                t = v.detach().cpu()
                if t.is_floating_point() and k not in ("state_mean", "state_std"):
                    t = t.to(torch.bfloat16)
                out[k] = t
        return out

    def save_adapter(self, out_dir: str | os.PathLike[str]) -> Path:
        """Save lightweight config + LoRA/state adapter (~40-60 MB) + HF model card."""
        from safetensors.torch import save_file

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(dst)
        save_file(self.adapter_state_dict(), str(dst / "adapter_model.safetensors"))
        meta = {
            "schema_version": 2,
            "base_model_id": self.config.base_model_id,
            "base_model_revision": self.config.base_model_revision,
            "codec_type": self.config.codec_type,
            "codec_revision": self.config.codec_revision,
            "env_id": self.config.env_id,
            "frame_hw": list(self.config.frame_hw),
            "video_fps": float(self.config.video_fps),
            "decision_hz": float(self.config.decision_hz),
            "reward_head_type": self.config.reward_head_type,
        }
        (dst / "vidyagym_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        card = (
            "---\n"
            f"base_model: {self.config.base_model_id or 'none'}\n"
            "library_name: vidyagym\n"
            "tags:\n"
            "  - world-model\n"
            "  - vidyagym\n"
            "  - waypoint\n"
            "---\n\n"
            f"# VidyaGym Waypoint World Model Adapter (`{self.config.env_id or 'custom'}`)\n\n"
            f"- Base model: `{self.config.base_model_id}`\n"
            f"- Codec: `{self.config.codec_type}` (`{self.config.frame_hw[1]}x{self.config.frame_hw[0]}`, "
            f"`temporal_chunk={self.config.temporal_chunk}`)\n"
            f"- Frame rate: `{self.config.video_fps} FPS` (`decision_hz={self.config.decision_hz} Hz`)\n"
            f"- Reward head: `{self.config.reward_head_type}`\n"
        )
        (dst / "README.md").write_text(card, encoding="utf-8")
        return dst

    @classmethod
    def from_adapter(
        cls,
        adapter_dir_or_repo: str | os.PathLike[str],
        *,
        revision: str | None = None,
        load_base: bool = True,
        load_codec: bool = False,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        allow_missing_adapter: bool = False,
    ) -> WaypointWorldModel:
        """Reconstruct `WaypointWorldModel` from a local directory OR HuggingFace Hub `repo_id`."""
        from safetensors.torch import load_file

        raw_src = str(adapter_dir_or_repo)
        p = Path(raw_src)
        if p.is_dir():
            src = p
        else:
            from huggingface_hub import snapshot_download

            src = Path(snapshot_download(repo_id=raw_src, revision=revision))

        cfg = WaypointConfig.from_pretrained(src)
        model = cls(cfg, load_base=load_base, load_codec=load_codec)
        adapter_path = src / "adapter_model.safetensors"
        if not adapter_path.is_file():
            if not allow_missing_adapter:
                raise FileNotFoundError(
                    f"Missing required adapter weights at {adapter_path} "
                    "(pass allow_missing_adapter=True only for base-only initialization)"
                )
        else:
            sd = load_file(str(adapter_path), device="cpu")
            expected_keys = set(model.adapter_state_dict().keys())
            loaded_keys = set(sd.keys())
            optional_compat = {"action_adapter.mouse_scale_xy"}
            missing_adapter = sorted((expected_keys - loaded_keys) - optional_compat)
            unexpected_adapter = sorted(loaded_keys - expected_keys)
            if missing_adapter or unexpected_adapter:
                raise RuntimeError(
                    f"Adapter weight mismatch in {adapter_path}: "
                    f"missing={missing_adapter[:8]} unexpected={unexpected_adapter[:8]}"
                )
            model.load_state_dict(sd, strict=False)
        if dtype is not None:
            model.dit.to(dtype=dtype)
        return model.to(device)

    def _tokens_to_grid(self, z_tokens: Tensor) -> Tensor:
        """Convert `(B, T, S_z, D_z)` -> `(B, T, C_lat, H_l, W_l)` for Waypoint DiT."""
        if z_tokens.ndim == 5:
            return z_tokens
        b, t, s_z, d_z = z_tokens.shape
        h_g, w_g = self.config.grid_hw
        p = self.config.patch_size
        c = self.config.latent_channels
        if s_z == h_g * w_g and d_z == c * p * p:
            return (
                z_tokens.view(b, t, h_g, w_g, c, p, p)
                .permute(0, 1, 4, 2, 5, 3, 6)
                .contiguous()
                .view(b, t, c, h_g * p, w_g * p)
            )
        # Fallback for state_only smoke mode
        return z_tokens.reshape(b, t, c, h_g * p, w_g * p)

    def _grid_to_tokens(self, z_grid: Tensor) -> Tensor:
        """Convert `(B, T, C_lat, H_l, W_l)` -> `(B, T, S_z, D_z)` for `BaseCodec` / `WorldMemory`."""
        b, t, c, h_l, w_l = z_grid.shape
        p = self.config.patch_size
        h_g, w_g = h_l // p, w_l // p
        return (
            z_grid.view(b, t, c, h_g, p, w_g, p)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .contiguous()
            .view(b, t, h_g * w_g, c * p * p)
        )

    def _denoise_step(
        self,
        z_t: Tensor,
        sigma: Tensor,
        *,
        ctrl_vec: Tensor | None,
        ctrl_residual: Tensor | None,
        state_residuals: list[Tensor] | None,
        past_kvs: list[tuple[Tensor, Tensor] | None] | None,
        t_offset: int,
        commit_kv: bool = False,
    ) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor] | None] | None]:
        """Run one DiT forward pass and return `(x0_pred, v_pred, next_kvs)`."""
        raw_out, next_kvs = self.dit.forward_latents(
            z_t,
            sigma,
            ctrl_vec=ctrl_vec,
            ctrl_residual=ctrl_residual,
            state_residuals=state_residuals,
            past_kvs=past_kvs,
            t_offset=t_offset,
            commit_kv=commit_kv,
        )
        sig_bc = sigma.view(sigma.shape[0], sigma.shape[1], 1, 1, 1).to(raw_out.dtype)
        if self.config.prediction_type == "x0":
            x0_pred = raw_out
            v_pred = (z_t.to(raw_out.dtype) - x0_pred) / sig_bc.clamp(min=1e-4)
        else:
            # Rectified flow velocity v = noise - x0 => x0 = z_t - sigma * v
            v_pred = raw_out
            x0_pred = z_t.to(raw_out.dtype) - sig_bc * v_pred
        return x0_pred, v_pred, next_kvs

    def _sample_chunk(
        self,
        *,
        b: int,
        device: torch.device,
        ctrl_vec: Tensor | None,
        ctrl_residual: Tensor | None,
        state_residuals: list[Tensor] | None,
        past_kvs: list[tuple[Tensor, Tensor] | None] | None,
        t_offset: int,
        sigmas: Sequence[float],
        grad_from: int | None = None,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Unified 4-step Rectified-Flow Euler ODE sampler shared by `training_step()` and `step()`.

        Follows `arXiv:2609.37107` §5.3: deterministic 4-step Euler integration along
        `sigmas = [1.0, 0.9, 0.75, 0.3, 0.0]` (`z_{i+1} = z_i + (sig_{i+1} - sig_i) * v_pred`)
        in fp32 accumulation with zero intermediate re-noising.
        """
        h_g, w_g = self.config.grid_hw
        p = self.config.patch_size
        c_lat = self.config.latent_channels
        h_l, w_l = h_g * p, w_g * p
        n_steps = len(sigmas) - 1

        if noise is not None:
            n_t = noise.to(device=device, dtype=torch.float32)
            if n_t.ndim == 6:
                z_cur = n_t[0]
            elif n_t.ndim == 5 and n_t.shape[0] == n_steps and b == 1 and n_t.shape[1] == c_lat:
                z_cur = n_t[0:1].unsqueeze(0)
            else:
                z_cur = self._tokens_to_grid(n_t)
        else:
            z_cur = torch.randn(
                (b, 1, c_lat, h_l, w_l),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )

        for s_idx in range(n_steps):
            sig_cur = float(sigmas[s_idx])
            sig_next = float(sigmas[s_idx + 1])
            d_sigma = sig_next - sig_cur  # negative step from sigma=1.0 toward 0.0
            sig_t = torch.full((b, 1), sig_cur, device=device, dtype=torch.float32)
            use_grad = grad_from is not None and s_idx >= grad_from
            with torch.set_grad_enabled(use_grad):
                _, v_pred, _ = self._denoise_step(
                    z_cur,
                    sig_t,
                    ctrl_vec=ctrl_vec,
                    ctrl_residual=ctrl_residual,
                    state_residuals=state_residuals,
                    past_kvs=past_kvs,
                    t_offset=t_offset,
                    commit_kv=False,
                )
                z_cur = z_cur + d_sigma * v_pred.float()
                if grad_from is not None and s_idx + 1 == grad_from:
                    z_cur = z_cur.detach()
        return z_cur.float()

    def training_step(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Dispatch to literature-backed PSO (default for 4-step distilled checkpoints) or legacy L1 mode."""
        if self.config.train_mode == "pso":
            loss, metrics, _ = self.pso_training_step(batch, discriminator=None, adv_weight=0.0)
            return loss, metrics
        return self._l1_training_step(batch)

    def discriminator_loss(
        self,
        discriminator: _LatentFeatureDiscriminator,
        aux: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, float]]:
        """ADM (ICCV 2025) Hinge GAN discriminator step on frozen Waypoint-1.5 DiT features."""
        z_real = aux["z_real_win"]
        z_fake = aux["z_fake_win"]
        cv_win = aux["ctrl_win"]
        b, tw = z_real.shape[0], z_real.shape[1]
        device = z_real.device

        sig_d = 0.05 + 0.45 * torch.rand(b, tw, device=device, dtype=torch.float32)
        sig_bc = sig_d.view(b, tw, 1, 1, 1)
        eps_d = torch.randn_like(z_real, dtype=torch.float32)
        z_real_n = (1.0 - sig_bc) * z_real.float() + sig_bc * eps_d
        z_fake_n = (1.0 - sig_bc) * z_fake.float() + sig_bc * eps_d

        with torch.no_grad(), disable_lora(self.dit):
            feats_real = self.dit.extract_features(z_real_n, sig_d, discriminator.layer_indices, ctrl_vec=cv_win)
            feats_fake = self.dit.extract_features(z_fake_n, sig_d, discriminator.layer_indices, ctrl_vec=cv_win)

        d_real = discriminator(feats_real)
        d_fake = discriminator(feats_fake)
        loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
        return loss_d, {
            "d_loss": float(loss_d.detach()),
            "d_real": float(d_real.mean().detach()),
            "d_fake": float(d_fake.mean().detach()),
        }

    def pso_training_step(
        self,
        batch: dict[str, Tensor],
        *,
        discriminator: _LatentFeatureDiscriminator | None = None,
        adv_weight: float = 0.0,
    ) -> tuple[Tensor, dict[str, float], dict[str, Tensor]]:
        """Online PSO (ICLR 2025) + Self-Forcing++ rolling-KV rollout + optional ADM discriminator G-step.

        Adapts a 4-step distilled checkpoint without regression-to-mean grey fog by optimizing the
        relative velocity-likelihood margin of real game chunks (`x_tau`) over on-policy 4-step
        rollout chunks (`x_rho`), anchored to the exact frozen base Waypoint-1.5 distribution (`p_pre`).
        """
        z_clean = self._tokens_to_grid(batch["z"])  # (B, T, C, H, W)
        b, t = z_clean.shape[0], z_clean.shape[1]
        device = z_clean.device

        ctrl_vec_base = self.action_adapter.build_ctrl_vec(batch["disc"], batch["cont"], use_base_scale=True)
        ctrl_vec = self.action_adapter.build_ctrl_vec(batch["disc"], batch["cont"], use_base_scale=False)
        act_feat = self.action_adapter.build_action_features(batch["disc"], batch["cont"])
        ctrl_res = self.action_adapter.to_ctrl(act_feat)
        dt_res = self.dt_adapter(batch.get("dt_chunk"))
        if dt_res is not None:
            ctrl_res = ctrl_res + dt_res

        if self.training:
            drop_mask = torch.rand(b, 1, 1, device=device) < 0.10
            if drop_mask.any():
                ctrl_vec = torch.where(drop_mask, torch.zeros_like(ctrl_vec), ctrl_vec)
                ctrl_vec_base = torch.where(drop_mask, torch.zeros_like(ctrl_vec_base), ctrl_vec_base)
                ctrl_res = torch.where(drop_mask, torch.zeros_like(ctrl_res), ctrl_res)

        state_res = (
            self.state_adapter(batch.get("state_chunk"), training=self.training)
            if self.state_adapter is not None and "state_chunk" in batch
            else None
        )

        # Self-Forcing++ rolling-KV on-policy rollout depth
        max_roll = min(max(int(self.config.sf_rollout_steps), 1), max(t - 1, 1))
        m_roll = int(torch.randint(1, max_roll + 1, (1,)).item()) if (self.training and max_roll > 1) else 1
        max_k_ctx = max(t - m_roll, 1)
        k_ctx = int(torch.randint(1, max_k_ctx + 1, (1,)).item()) if max_k_ctx > 1 else (1 if t > 1 else 0)

        # Clean KV prefill (Waypoint-1.5 §5.2: distilled model expects clean σ_ctx = 0.0 history)
        if k_ctx > 0:
            with torch.no_grad():
                ctx_noise_max = float(self.config.ctx_noise_max)
                if self.training and ctx_noise_max > 0.0 and bool(torch.rand(1).item() < 0.5):
                    sig_ctx = torch.rand(b, k_ctx, device=device, dtype=torch.float32) * ctx_noise_max
                    z_ctx_in = (1.0 - sig_ctx.view(b, k_ctx, 1, 1, 1)) * z_clean[:, :k_ctx].float() + (
                        sig_ctx.view(b, k_ctx, 1, 1, 1) * torch.randn_like(z_clean[:, :k_ctx], dtype=torch.float32)
                    )
                else:
                    sig_ctx = torch.zeros(b, k_ctx, device=device, dtype=torch.float32)
                    z_ctx_in = z_clean[:, :k_ctx]
                _, _, past_kvs = self._denoise_step(
                    z_ctx_in,
                    sig_ctx,
                    ctrl_vec=ctrl_vec[:, :k_ctx],
                    ctrl_residual=ctrl_res[:, :k_ctx],
                    state_residuals=[sr[:, :k_ctx] for sr in state_res] if state_res is not None else None,
                    past_kvs=None,
                    t_offset=0,
                    commit_kv=True,
                )
            z_prev_roll = z_clean[:, k_ctx - 1 : k_ctx].float()
        else:
            past_kvs = None
            z_prev_roll = z_clean[:, 0:1].float()

        sched = [float(s) for s in self.config.scheduler_sigmas]
        if not sched or sched[-1] != 0.0:
            sched = list(WAYPOINT_15_SIGMAS)
        n_steps = len(sched) - 1

        # On-policy multi-step rollout under exact compacted rolling KV cache (no_grad)
        for roll_j in range(m_roll - 1):
            t_cur = k_ctx + roll_j
            cv_j = ctrl_vec[:, t_cur : t_cur + 1]
            cr_j = ctrl_res[:, t_cur : t_cur + 1]
            sr_j = [sr[:, t_cur : t_cur + 1] for sr in state_res] if state_res is not None else None
            with torch.no_grad():
                x0_prev = self._sample_chunk(
                    b=b,
                    device=device,
                    ctrl_vec=cv_j,
                    ctrl_residual=cr_j,
                    state_residuals=sr_j,
                    past_kvs=past_kvs,
                    t_offset=t_cur,
                    sigmas=sched,
                    grad_from=None,
                )
                sig_zero_1 = torch.zeros(b, 1, device=device, dtype=torch.float32)
                _, _, past_kvs = self._denoise_step(
                    x0_prev,
                    sig_zero_1,
                    ctrl_vec=cv_j,
                    ctrl_residual=cr_j,
                    state_residuals=sr_j,
                    past_kvs=past_kvs,
                    t_offset=t_cur,
                    commit_kv=True,
                )
                z_prev_roll = x0_prev.float()

        target_idx = min(k_ctx + m_roll - 1, t - 1)
        x_tau = z_clean[:, target_idx : target_idx + 1].float()  # (B, 1, C, H, W)
        cv_t = ctrl_vec[:, target_idx : target_idx + 1]
        cv_t_base = ctrl_vec_base[:, target_idx : target_idx + 1]
        cr_t = ctrl_res[:, target_idx : target_idx + 1]
        sr_t = [sr[:, target_idx : target_idx + 1] for sr in state_res] if state_res is not None else None

        # Generate reference rollout x_rho from frozen base p_pre (ICLR 2025 PSO Eq. 5: avoids self-feedback blowup!)
        with torch.no_grad(), disable_lora(self.dit):
            x_rho = self._sample_chunk(
                b=b,
                device=device,
                ctrl_vec=cv_t_base,
                ctrl_residual=None,
                state_residuals=None,
                past_kvs=past_kvs,
                t_offset=target_idx,
                sigmas=sched,
                grad_from=None,
            ).float()

        # On-policy student rollout x0_sf (with truncated BPTT only when ADM generator adversarial loss is active)
        use_adv = discriminator is not None and float(adv_weight) > 0.0
        if use_adv or discriminator is not None:
            grad_from = max(0, n_steps - 2) if use_adv else None
            x0_sf = self._sample_chunk(
                b=b,
                device=device,
                ctrl_vec=cv_t,
                ctrl_residual=cr_t,
                state_residuals=sr_t,
                past_kvs=past_kvs,
                t_offset=target_idx,
                sigmas=sched,
                grad_from=grad_from,
            )
        else:
            x0_sf = x_rho

        # --- 1) Online PSO (ICLR 2025, Eq. 5-7) across the 4 distilled sigmas ---
        nonzero_sigs = [s for s in sched if s > 0.0] or [1.0, 0.9, 0.75, 0.3]
        sig_table = torch.tensor(nonzero_sigs, device=device, dtype=torch.float32)
        sig_s = sig_table[torch.randint(0, sig_table.numel(), (b, 1), device=device)]
        sig_bc = sig_s.view(b, 1, 1, 1, 1)
        eps = torch.randn_like(x_tau, dtype=torch.float32)

        z_tau_s = (1.0 - sig_bc) * x_tau + sig_bc * eps
        z_rho_s = (1.0 - sig_bc) * x_rho + sig_bc * eps
        v_tau_gt = eps - x_tau
        v_rho_gt = eps - x_rho

        _, v_th_tau, _ = self._denoise_step(
            z_tau_s,
            sig_s,
            ctrl_vec=cv_t,
            ctrl_residual=cr_t,
            state_residuals=sr_t,
            past_kvs=past_kvs,
            t_offset=target_idx,
            commit_kv=False,
        )
        _, v_th_rho, _ = self._denoise_step(
            z_rho_s,
            sig_s,
            ctrl_vec=cv_t,
            ctrl_residual=cr_t,
            state_residuals=sr_t,
            past_kvs=past_kvs,
            t_offset=target_idx,
            commit_kv=False,
        )

        # Frozen unadapted Waypoint-1.5 reference distribution p_pre (zero extra VRAM via disable_lora)
        with torch.no_grad(), disable_lora(self.dit):
            _, v_pre_tau, _ = self._denoise_step(
                z_tau_s,
                sig_s,
                ctrl_vec=cv_t_base,
                ctrl_residual=None,
                state_residuals=None,
                past_kvs=past_kvs,
                t_offset=target_idx,
                commit_kv=False,
            )
            _, v_pre_rho, _ = self._denoise_step(
                z_rho_s,
                sig_s,
                ctrl_vec=cv_t_base,
                ctrl_residual=None,
                state_residuals=None,
                past_kvs=past_kvs,
                t_offset=target_idx,
                commit_kv=False,
            )

        l_th_tau = (v_th_tau.float() - v_tau_gt).pow(2).mean(dim=(1, 2, 3, 4))
        l_th_rho = (v_th_rho.float() - v_rho_gt).pow(2).mean(dim=(1, 2, 3, 4))
        l_pre_tau = (v_pre_tau.float() - v_tau_gt).pow(2).mean(dim=(1, 2, 3, 4))
        l_pre_rho = (v_pre_rho.float() - v_rho_gt).pow(2).mean(dim=(1, 2, 3, 4))

        beta = float(self.config.pso_beta)
        delta = (l_th_tau - l_pre_tau) - (l_th_rho - l_pre_rho)  # negative => prefers real over frozen base rollout
        loss_pso = F.softplus(beta * delta).mean()
        # DPOP positive-anchor guard + mild adapter residual norm reg so conditioning stays strictly in-manifold
        loss_pos_guard = F.relu(l_th_tau - l_pre_tau).mean()
        res_reg = cr_t.float().pow(2).mean()
        if sr_t is not None and len(sr_t) > 0:
            res_reg = res_reg + sum(r.float().pow(2).mean() for r in sr_t) / len(sr_t)
        loss = loss_pso + 0.25 * loss_pos_guard + 1e-3 * res_reg

        # --- 2) Optional ADM 3D Latent Discriminator G-step on 2-chunk temporal window ---
        win_start = max(target_idx - 1, 0)
        z_real_win = z_clean[:, win_start : target_idx + 1].float()
        z_fake_win = torch.cat([z_prev_roll.detach(), x0_sf], dim=1) if target_idx >= 1 else x0_sf
        cv_win = ctrl_vec_base[:, win_start : target_idx + 1].detach()

        g_adv_val = 0.0
        if use_adv and discriminator is not None:
            tw = z_fake_win.shape[1]
            sig_d = 0.05 + 0.45 * torch.rand(b, tw, device=device, dtype=torch.float32)
            sig_dbc = sig_d.view(b, tw, 1, 1, 1)
            z_fake_n = (1.0 - sig_dbc) * z_fake_win + sig_dbc * torch.randn_like(z_fake_win)

            prev_req = [p.requires_grad for p in discriminator.parameters()]
            for p in discriminator.parameters():
                p.requires_grad_(False)
            try:
                with disable_lora(self.dit):
                    feats_fake = self.dit.extract_features(
                        z_fake_n, sig_d, discriminator.layer_indices, ctrl_vec=cv_win
                    )
                g_adv = -discriminator(feats_fake).mean()
            finally:
                for p, r in zip(discriminator.parameters(), prev_req, strict=True):
                    p.requires_grad_(r)
            loss = loss + float(adv_weight) * g_adv
            g_adv_val = float(g_adv.detach())

        metrics: dict[str, float] = {
            "loss": float(loss.detach()),
            "pso_loss": float(loss_pso.detach()),
            "pso_margin": float((-delta).mean().detach()),
            "pso_acc": float((delta < 0.0).float().mean().detach()),
            "pos_guard": float(loss_pos_guard.detach()),
            "g_adv": g_adv_val,
            "k_ctx": float(k_ctx),
            "m_roll": float(m_roll),
        }

        # --- 3) Optional video-latent reward + done head ---
        if self.video_reward_head is not None and "reward" in batch and "done" in batch:
            vr_loss, vr_m = self.video_reward_head.loss(
                z_clean.detach(),
                act_feat,
                batch["reward"],
                batch["done"],
                mask=batch.get("valid"),
            )
            loss = loss + 0.25 * vr_loss
            metrics["video_reward_ce"] = vr_m["reward_ce"]
            metrics["video_done_bce"] = vr_m["done_bce"]
            metrics["loss"] = float(loss.detach())

        with torch.no_grad():
            x0_mse = (x0_sf.detach().float() - x_tau).pow(2).mean()
        metrics["x0_mse"] = float(x0_mse.detach())

        aux_d = {
            "z_real_win": z_real_win.detach(),
            "z_fake_win": z_fake_win.detach(),
            "ctrl_win": cv_win,
        }
        return loss, metrics, aux_d

    def _l1_training_step(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Legacy 4-step-sigma-matched Self-Forcing L1 regression loss."""
        z_clean = self._tokens_to_grid(batch["z"])  # (B, T, C, H, W)
        b, t = z_clean.shape[0], z_clean.shape[1]
        device = z_clean.device

        # --- 1) Sharp 4-step Self-Forcing rollout loss on next chunk (matches inference sampler 1:1!) ---
        ctrl_vec = self.action_adapter.build_ctrl_vec(batch["disc"], batch["cont"])
        act_feat = self.action_adapter.build_action_features(batch["disc"], batch["cont"])
        ctrl_res = self.action_adapter.to_ctrl(act_feat)
        dt_res = self.dt_adapter(batch.get("dt_chunk"))
        if dt_res is not None:
            ctrl_res = ctrl_res + dt_res

        if self.training:
            drop_mask = torch.rand(b, 1, 1, device=device) < 0.10
            if drop_mask.any():
                ctrl_vec = torch.where(drop_mask, torch.zeros_like(ctrl_vec), ctrl_vec)
                ctrl_res = torch.where(drop_mask, torch.zeros_like(ctrl_res), ctrl_res)

        state_res = (
            self.state_adapter(batch.get("state_chunk"), training=self.training)
            if self.state_adapter is not None and "state_chunk" in batch
            else None
        )

        max_roll = min(max(int(self.config.sf_rollout_steps), 1), max(t - 1, 1))
        m_roll = int(torch.randint(1, max_roll + 1, (1,)).item()) if (self.training and max_roll > 1) else 1
        max_k_ctx = max(t - m_roll, 1)
        k_ctx = int(torch.randint(1, max_k_ctx + 1, (1,)).item()) if max_k_ctx > 1 else (1 if t > 1 else 0)

        # Prefill KV cache on [0..k_ctx-1] with Diffusion-Forcing context noise augmentation (50% clean, 50% noisy)
        if k_ctx > 0:
            with torch.no_grad():
                ctx_noise_max = float(self.config.ctx_noise_max)
                if self.training and ctx_noise_max > 0.0 and bool(torch.rand(1).item() < 0.5):
                    sig_ctx = torch.rand(b, k_ctx, device=device, dtype=torch.float32) * ctx_noise_max
                    z_ctx_in = (1.0 - sig_ctx.view(b, k_ctx, 1, 1, 1)) * z_clean[:, :k_ctx].float() + (
                        sig_ctx.view(b, k_ctx, 1, 1, 1) * torch.randn_like(z_clean[:, :k_ctx], dtype=torch.float32)
                    )
                else:
                    sig_ctx = torch.zeros(b, k_ctx, device=device, dtype=torch.float32)
                    z_ctx_in = z_clean[:, :k_ctx]
                _, _, past_kvs = self._denoise_step(
                    z_ctx_in,
                    sig_ctx,
                    ctrl_vec=ctrl_vec[:, :k_ctx],
                    ctrl_residual=ctrl_res[:, :k_ctx],
                    state_residuals=[sr[:, :k_ctx] for sr in state_res] if state_res is not None else None,
                    past_kvs=None,
                    t_offset=0,
                    commit_kv=True,
                )
        else:
            past_kvs = None

        sched = [float(s) for s in self.config.scheduler_sigmas]
        if not sched or sched[-1] != 0.0:
            sched = list(WAYPOINT_15_SIGMAS)
        n_steps = len(sched) - 1
        grad_from = max(0, n_steps - 2)  # truncated BPTT through last 2 Euler steps

        # Multi-step Self-Forcing: run (m_roll - 1) no-grad predicted chunks + KV commits to cure exposure bias
        for roll_j in range(m_roll - 1):
            t_cur = k_ctx + roll_j
            cv_j = ctrl_vec[:, t_cur : t_cur + 1]
            cr_j = ctrl_res[:, t_cur : t_cur + 1]
            sr_j = [sr[:, t_cur : t_cur + 1] for sr in state_res] if state_res is not None else None
            with torch.no_grad():
                x0_prev = self._sample_chunk(
                    b=b,
                    device=device,
                    ctrl_vec=cv_j,
                    ctrl_residual=cr_j,
                    state_residuals=sr_j,
                    past_kvs=past_kvs,
                    t_offset=t_cur,
                    sigmas=sched,
                    grad_from=None,
                )
                sig_zero_1 = torch.zeros(b, 1, device=device, dtype=torch.float32)
                _, _, past_kvs = self._denoise_step(
                    x0_prev,
                    sig_zero_1,
                    ctrl_vec=cv_j,
                    ctrl_residual=cr_j,
                    state_residuals=sr_j,
                    past_kvs=past_kvs,
                    t_offset=t_cur,
                    commit_kv=True,
                )

        target_idx = min(k_ctx + m_roll - 1, t - 1)
        z_target = z_clean[:, target_idx : target_idx + 1].float()  # (B, 1, C, H, W)
        cv_t = ctrl_vec[:, target_idx : target_idx + 1]
        cr_t = ctrl_res[:, target_idx : target_idx + 1]
        sr_t = [sr[:, target_idx : target_idx + 1] for sr in state_res] if state_res is not None else None

        x0_sf = self._sample_chunk(
            b=b,
            device=device,
            ctrl_vec=cv_t,
            ctrl_residual=cr_t,
            state_residuals=sr_t,
            past_kvs=past_kvs,
            t_offset=target_idx,
            sigmas=sched,
            grad_from=grad_from,
        )

        # Sharp Charbonnier/Smooth-L1 + spatial gradient (edge) loss in latent space
        l1_sf = F.smooth_l1_loss(x0_sf, z_target, beta=0.1)
        grad_terms: list[Tensor] = []
        if z_target.shape[-1] > 1:
            dx_pred = x0_sf[..., :, 1:] - x0_sf[..., :, :-1]
            dx_gt = z_target[..., :, 1:] - z_target[..., :, :-1]
            grad_terms.append(F.l1_loss(dx_pred, dx_gt))
        if z_target.shape[-2] > 1:
            dy_pred = x0_sf[..., 1:, :] - x0_sf[..., :-1, :]
            dy_gt = z_target[..., 1:, :] - z_target[..., :-1, :]
            grad_terms.append(F.l1_loss(dy_pred, dy_gt))
        grad_sf = sum(grad_terms) / len(grad_terms) if grad_terms else x0_sf.new_zeros((), dtype=torch.float32)

        # --- 2) O(1)-VRAM low-sigma (0.25 / 0.50) flow-matching stabilizer (<= 8 chunks around target_idx) ---
        fm_len = min(t, 8)
        fm_start = max(0, min(target_idx - fm_len + 1, t - fm_len))
        fm_end = fm_start + fm_len
        z_fm = z_clean[:, fm_start:fm_end]
        cv_fm = ctrl_vec[:, fm_start:fm_end]
        cr_fm = ctrl_res[:, fm_start:fm_end]
        sr_fm = [sr[:, fm_start:fm_end] for sr in state_res] if state_res is not None else None

        low_sigs = torch.tensor([0.25, 0.50], device=device, dtype=torch.float32)
        idx = torch.randint(0, low_sigs.numel(), (b, fm_len), device=device)
        sigma = low_sigs[idx]
        clean_prefix = max(min(k_ctx - fm_start, fm_len - 1), 0)
        if clean_prefix > 0:
            sigma[:, :clean_prefix] = 0.0
        noise = torch.randn_like(z_fm, dtype=torch.float32)
        sig_bc = sigma.view(b, fm_len, 1, 1, 1)
        z_noisy = (1.0 - sig_bc) * z_fm.float() + sig_bc * noise

        x0_fm, v_fm, _ = self._denoise_step(
            z_noisy,
            sigma,
            ctrl_vec=cv_fm,
            ctrl_residual=cr_fm,
            state_residuals=sr_fm,
            past_kvs=None,
            t_offset=0,
            commit_kv=False,
        )
        v_target = noise - z_fm.float()
        err = (
            (x0_fm.float() - z_fm.float()).abs().mean(dim=(2, 3, 4))
            if self.config.prediction_type == "x0"
            else F.smooth_l1_loss(v_fm.float(), v_target, beta=0.2, reduction="none").mean(dim=(2, 3, 4))
        )
        mask = (sigma > 0.0).float()
        loss_fm = (err * mask).sum() / mask.sum().clamp(min=1.0)

        loss = l1_sf + 0.5 * grad_sf + 0.25 * loss_fm
        metrics: dict[str, float] = {
            "loss": float(loss.detach()),
            "l1_sf": float(l1_sf.detach()),
            "grad_sf": float(grad_sf.detach()),
            "k_ctx": float(k_ctx),
            "m_roll": float(m_roll),
        }

        # --- 3) Optional video-latent reward + done head (for RGB-only / state-free games) ---
        if self.video_reward_head is not None and "reward" in batch and "done" in batch:
            vr_loss, vr_m = self.video_reward_head.loss(
                z_clean.detach(),
                act_feat,
                batch["reward"],
                batch["done"],
                mask=batch.get("valid"),
            )
            loss = loss + 0.25 * vr_loss
            metrics["video_reward_ce"] = vr_m["reward_ce"]
            metrics["video_done_bce"] = vr_m["done_bce"]
            metrics["loss"] = float(loss.detach())

        with torch.no_grad():
            x0_mse = (x0_sf - z_target).pow(2).mean()
        metrics["x0_mse"] = float(x0_mse.detach())
        return loss, metrics

    def state_training_step(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Native-tick (`C_t = 1`) training step for `FlowStateDynamics` (~15M, trains in ~1-2 min)."""
        if self.state_dynamics is None or self.state_action_encoder is None:
            raise RuntimeError("`use_state_dynamics` is disabled on this WaypointWorldModel")
        act_tok = self.state_action_encoder.encode_ticks(batch["disc"], batch["cont"])
        return self.state_dynamics.loss(
            batch["state"],
            act_tok,
            batch["reward"],
            batch["done"],
            valid=batch.get("valid"),
            dt=batch.get("dt"),
        )

    @torch.no_grad()
    def init_memory(
        self,
        init_obs_or_z: Tensor | None = None,
        *,
        init_state: Tensor | None = None,
        is_latent: bool = False,
        prefix_disc: Tensor | None = None,
        prefix_cont: Tensor | None = None,
        prefix_state: Tensor | None = None,
        prefix_dt: Tensor | None = None,
    ) -> WorldMemory:
        """Encode initial clip/latent and prefill the clean KV cache at `t = 0..T_ctx-1`."""
        device = next(self.parameters()).device
        z_tokens: Tensor | None = None
        pred_mem: dict[str, Any] | None = None

        if init_obs_or_z is not None:
            x = init_obs_or_z.to(device)
            if not is_latent:
                # Expect (B, T_px, 3, H, W) or (T_px, 3, H, W)
                if x.ndim == 4:
                    x = x.unsqueeze(0)
                z_tokens = self.codec.encode(x)  # (B, T_lat, S_z, D_z)
            else:
                z_tokens = x
                if z_tokens.ndim == 3:
                    z_tokens = z_tokens.unsqueeze(0)
                if z_tokens.ndim == 5:
                    # (B, T, C, H, W) -> (B, T, S_z, D_z)
                    z_tokens = self._grid_to_tokens(z_tokens)

            z_grid = self._tokens_to_grid(z_tokens)  # (B, T_ctx, C, H, W)
            b, t_ctx = z_grid.shape[0], z_grid.shape[1]
            sigma_zero = torch.zeros(b, t_ctx, device=device, dtype=torch.float32)

            p_ctrl_vec = None
            p_ctrl_res = None
            if prefix_disc is not None and prefix_cont is not None:
                pd = prefix_disc.to(device)
                pc = prefix_cont.to(device)
                p_ctrl_vec = self.action_adapter.build_ctrl_vec(pd, pc)
                p_ctrl_res = self.action_adapter.build_residual(pd, pc)
            if prefix_dt is not None:
                dt_r = self.dt_adapter(prefix_dt.to(device))
                if dt_r is not None:
                    p_ctrl_res = dt_r if p_ctrl_res is None else (p_ctrl_res + dt_r)
            p_state_res = None
            if prefix_state is not None and self.state_adapter is not None:
                p_state_res = self.state_adapter(prefix_state.to(device), training=False)

            _, _, kvs = self._denoise_step(
                z_grid,
                sigma_zero,
                ctrl_vec=p_ctrl_vec,
                ctrl_residual=p_ctrl_res,
                state_residuals=p_state_res,
                past_kvs=None,
                t_offset=0,
                commit_kv=True,
            )
            pred_mem = {"kvs": kvs, "t_offset": t_ctx}
            z_last = z_tokens[:, -1:].contiguous()  # (B, 1, S_z, D_z) -> matches (B, N, S_z, D_z)
        else:
            z_last = None

        st: Tensor | None = None
        if init_state is not None:
            st = init_state.to(device).float()
            if st.ndim == 1:
                st = st.unsqueeze(0)

        return WorldMemory(
            z=z_last,
            state=st,
            pred_mem=pred_mem,
            state_mem=None,
            n_agents=self.config.n_agents,
        )

    def sample_decode_tail(
        self,
        pred_mem: dict[str, Any],
        *,
        batch_size: int,
        sigmas: Sequence[float] | None = None,
        grad_from: int | None = None,
    ) -> Tensor:
        """Predict an uncommitted decoder-only latent with neutral controls.

        Use a private noise stream so rendering cannot advance the caller's RNG,
        simulation, state dynamics or KV cache. No future actions are queried.
        """
        device = self.dit.patchify.weight.device
        tail = self._sample_chunk(
            b=batch_size,
            device=device,
            ctrl_vec=torch.zeros(batch_size, 1, self.config.ctrl_dim, device=device),
            ctrl_residual=None,
            state_residuals=None,
            past_kvs=pred_mem["kvs"],
            t_offset=pred_mem["t_offset"],
            sigmas=self.config.scheduler_sigmas if sigmas is None else sigmas,
            grad_from=grad_from,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        return self._grid_to_tokens(tail)

    @torch.no_grad()
    def decode_rollout(
        self, tokens: Tensor, pred_mem: dict[str, Any], *, sigmas: Sequence[float] | None = None
    ) -> Tensor:
        """Flush a trimmed video decoder once, after the last committed chunk."""
        codec = self.codec
        if self.config.predict_decode_tail and isinstance(codec, TAEHVCodec) and codec.needs_decode_tail:
            tail = self.sample_decode_tail(pred_mem, batch_size=tokens.size(0), sigmas=sigmas)
            return codec.decode(tokens, tail=tail)
        return codec.decode(tokens)

    @torch.no_grad()
    def step(
        self,
        mem: WorldMemory,
        disc_action: Tensor,
        cont_action: Tensor,
        *,
        decode: bool = True,
        steps: int | None = None,
        state_steps: int = 8,
        fixed_eps: Tensor | None = None,
        generator: torch.Generator | None = None,
        dt_chunk: Tensor | None = None,
        state_override: Tensor | None = None,
        state_only: bool = False,
        render_agents: Sequence[int] | None = None,
        game_id: Tensor | None = None,
    ) -> tuple[WorldStep, WorldMemory]:
        """Pure functional 4-step KV-cached streaming transition (`WorldStep, next_mem`)."""
        del render_agents, game_id
        device = next(self.parameters()).device
        disc = disc_action.to(device)
        cont = cont_action.to(device)

        # 1) Optional native-tick `FlowStateDynamics` rollout (or supplied ground-truth state override)
        next_state_mem = mem.state_mem
        cur_state = mem.state
        state_traj: Tensor | None = None
        rew_traj: Tensor | None = None
        done_traj: Tensor | None = None
        unc_traj: Tensor | None = None

        if state_override is not None:
            state_traj = state_override.to(device).float()
            if state_traj.ndim == 2:
                state_traj = state_traj.unsqueeze(0)
            cur_state = state_traj[:, -1]
        elif self.state_dynamics is not None and self.state_action_encoder is not None and cur_state is not None:
            # Handle (B, N, K) for state_only or (B, N, C_t, K) for chunked video step
            if disc.ndim == 3:
                disc_st = disc.unsqueeze(2)
                cont_st = cont.unsqueeze(2)
            else:
                disc_st = disc
                cont_st = cont
            n_ticks = disc_st.shape[2]
            tick_dt: Tensor | None = None
            if dt_chunk is not None:
                tick_dt = (dt_chunk.to(device).float() / float(max(n_ticks, 1))).view(-1)
            st_list, r_list, d_list, u_list = [], [], [], []
            for tick in range(n_ticks):
                a_tok = self.state_action_encoder.encode_ticks(
                    disc_st[:, :, tick, :], cont_st[:, :, tick, :]
                )
                s_step = self.state_dynamics.step(
                    cur_state, a_tok, next_state_mem, steps=state_steps, dt=tick_dt
                )
                cur_state = s_step.state
                next_state_mem = s_step.mem
                st_list.append(s_step.state)
                r_list.append(s_step.reward)
                d_list.append(s_step.done)
                if s_step.uncertainty is not None:
                    u_list.append(s_step.uncertainty)
            state_traj = torch.stack(st_list, dim=1)  # (B, n_ticks, D_s)
            rew_traj = torch.stack(r_list, dim=2)     # (B, N, n_ticks)
            done_traj = torch.stack(d_list, dim=1)    # (B, n_ticks)
            unc_traj = torch.stack(u_list, dim=1) if u_list else None

        if state_only:
            out = WorldStep(
                z_next=mem.z,
                frames=None,
                state=state_traj,
                reward=rew_traj,
                done=done_traj,
                uncertainty=unc_traj,
            )
            return out, WorldMemory(
                z=mem.z,
                state=cur_state,
                pred_mem=mem.pred_mem,
                state_mem=next_state_mem,
                n_agents=mem.n_agents,
            )

        # 2) Waypoint-1.5 4-step KV-cached denoising rollout
        assert mem.z is not None and isinstance(mem.pred_mem, dict)
        b = mem.z.shape[0]

        # Extract agent-0 actions for single-POV Waypoint stream: (B, 1, C_t, K) or (B, 1, K)
        d0 = disc[:, 0:1] if disc.ndim >= 3 else disc.unsqueeze(1)
        c0 = cont[:, 0:1] if cont.ndim >= 3 else cont.unsqueeze(1)
        ctrl_vec = self.action_adapter.build_ctrl_vec(d0, c0)
        act_feat = self.action_adapter.build_action_features(d0, c0)
        ctrl_res = self.action_adapter.to_ctrl(act_feat)
        if dt_chunk is not None:
            dt_t = dt_chunk.to(device).float()
            if dt_t.ndim == 1:
                dt_t = dt_t.unsqueeze(1)
            dt_res = self.dt_adapter(dt_t)
            if dt_res is not None:
                ctrl_res = ctrl_res + dt_res

        state_res = None
        if self.state_adapter is not None and state_traj is not None:
            if state_traj.shape[1] == self.config.temporal_chunk:
                state_res = self.state_adapter(state_traj.unsqueeze(1), training=False)

        past_kvs = mem.pred_mem["kvs"]
        t_off = int(mem.pred_mem["t_offset"])

        # Schedule: default Waypoint-1.5 4-step sigmas [1.0, 0.9, 0.75, 0.3, 0.0]
        if steps is None or steps == len(self.config.scheduler_sigmas) - 1:
            sigmas = list(self.config.scheduler_sigmas)
        else:
            sigmas = torch.linspace(1.0, 0.0, int(steps) + 1).tolist()

        z_cur = self._sample_chunk(
            b=b,
            device=device,
            ctrl_vec=ctrl_vec,
            ctrl_residual=ctrl_res,
            state_residuals=state_res,
            past_kvs=past_kvs,
            t_offset=t_off,
            sigmas=sigmas,
            grad_from=None,
            noise=fixed_eps,
            generator=generator,
        )

        # Commit clean denoised frame into KV cache at sigma = 0.0
        sig_zero = torch.zeros(b, 1, device=device, dtype=torch.float32)
        _, _, next_kvs = self._denoise_step(
            z_cur,
            sig_zero,
            ctrl_vec=ctrl_vec,
            ctrl_residual=ctrl_res,
            state_residuals=state_res,
            past_kvs=past_kvs,
            t_offset=t_off,
            commit_kv=True,
        )

        # Optional video-latent reward + done prediction when state dynamics are not producing them
        if rew_traj is None and self.video_reward_head is not None:
            rew_traj, done_traj = self.video_reward_head.predict(z_cur, act_feat)

        z_tok_next = self._grid_to_tokens(z_cur)  # (B, 1, S_z, D_z)
        next_pred_mem = {"kvs": next_kvs, "t_offset": t_off + 1}
        frames: Tensor | None = None
        if decode:
            # Retain the previous chunk as decoder history, not as the flush latent.
            if mem.z is not None and self.config.temporal_chunk > 1:
                z_pair = torch.cat([mem.z, z_tok_next], dim=1)
                dec = self.decode_rollout(z_pair, next_pred_mem, sigmas=sigmas)[:, -self.config.temporal_chunk :]
            else:
                dec = self.codec.decode(z_tok_next)  # (B, C_t, 3, H, W)
            frames = dec.unsqueeze(1)  # (B, 1, C_t, 3, H, W)

        next_mem = WorldMemory(
            z=z_tok_next,
            state=cur_state,
            pred_mem=next_pred_mem,
            state_mem=next_state_mem,
            n_agents=mem.n_agents,
        )
        out = WorldStep(
            z_next=z_tok_next,
            frames=frames,
            state=state_traj,
            reward=rew_traj,
            done=done_traj,
            uncertainty=unc_traj,
        )
        return out, next_mem


def waypoint_config(
    *,
    env_id: str = "",
    disc_heads: Sequence[int] = (),
    cont_dim: int = 0,
    state_dim: int = 0,
    n_agents: int = 1,
    agent_ids: Sequence[str] = ("agent_0",),
    base_model_id: str = "Overworld/Waypoint-1.5-1B-360P",
    codec_type: str = "taehv1_5",
    frame_hw: tuple[int, int] = (256, 512),
    lora_r: int = 8,
    use_state_dynamics: bool = True,
    **kwargs: Any,
) -> WaypointConfig:
    """Convenience constructor for a game-specific Waypoint-1.5 + LoRA + SCWM config."""
    return WaypointConfig(
        base_model_id=base_model_id,
        codec_type=codec_type,
        frame_hw=frame_hw,
        lora_r=lora_r,
        lora_alpha=float(lora_r),
        env_id=env_id,
        disc_heads=disc_heads,
        cont_dim=cont_dim,
        state_dim=state_dim,
        n_agents=n_agents,
        agent_ids=agent_ids,
        use_state_dynamics=use_state_dynamics,
        **kwargs,
    )
