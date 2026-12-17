"""Core 3-ABC contract & pure functional memory/step dataclasses for VidyaGym's WDDQ world models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from transformers import PreTrainedModel


def _mask_pred_mem(mem: Any, done_mask: Tensor, fresh: Any, n_agents: int) -> Any:
    """Selectively replace per-block predictor recurrent memory or KV caches for finished batch rows."""
    if mem is None:
        return None
    if isinstance(mem, dict):
        return {
            k: _mask_pred_mem(v, done_mask, fresh.get(k) if isinstance(fresh, dict) else None, n_agents)
            for k, v in mem.items()
        }
    b = done_mask.shape[0]
    row_done = done_mask.to(torch.bool).unsqueeze(1).expand(b, n_agents).reshape(b * n_agents)
    out = []
    for idx, cur in enumerate(mem):
        src = fresh[idx] if fresh is not None else None
        if cur is None:
            out.append(None)
        elif isinstance(cur, Tensor):
            mask = row_done.view(-1, *([1] * (cur.ndim - 1)))
            repl = src if src is not None else torch.zeros_like(cur)
            out.append(torch.where(mask, repl, cur))
        elif isinstance(cur, tuple) and len(cur) == 2:
            # CausalTemporalAttn / BeyondPixels KV cache: (k, v) with leading dim B * N * S
            k, v = cur
            s = max(k.shape[0] // (b * n_agents), 1)
            mask = row_done.unsqueeze(1).expand(b * n_agents, s).reshape(-1, 1, 1, 1)
            fk, fv = src if src is not None else (torch.zeros_like(k), torch.zeros_like(v))
            out.append((torch.where(mask, fk, k), torch.where(mask, fv, v)))
        else:
            out.append(cur)
    return out


def _mask_state_mem(mem: Any, done_mask: Tensor, fresh: Any) -> Any:
    """Selectively zero/reset FlowStateDynamics rolling KV cache & valid mask for finished envs."""
    if mem is None:
        return None
    kvs, valid = mem  # kvs: list[(k, v)] of (B, H, ctx, hd), valid: (B, ctx) bool
    done_b = done_mask.to(torch.bool)
    fresh_kvs = fresh[0] if fresh is not None else None
    fresh_valid = fresh[1] if fresh is not None else None

    new_kvs = []
    for idx, (k, v) in enumerate(kvs):
        m = done_b.view(-1, 1, 1, 1)
        fk, fv = fresh_kvs[idx] if fresh_kvs is not None else (torch.zeros_like(k), torch.zeros_like(v))
        new_kvs.append((torch.where(m, fk, k), torch.where(m, fv, v)))

    v_mask = done_b.view(-1, 1)
    repl_valid = fresh_valid if fresh_valid is not None else torch.zeros_like(valid)
    new_valid = torch.where(v_mask, repl_valid, valid)
    return (new_kvs, new_valid)


@dataclass
class WorldMemory:
    """Pure functional rollout state (supports B=512 batched RL, done resets, & WDDQ resampling)."""

    z: Tensor | None                # (B, N, S_z, D_z) last committed latent chunk
    state: Tensor | None = None     # (B, D_s) last committed native-tick global state (Tier 2)
    pred_mem: Any = None            # per-block GatedDeltaNet state or rolling KV cache
    state_mem: Any = None           # FlowStateDynamics rolling (kvs, valid_mask)
    n_agents: int = 1

    def reset_where(self, done_mask: Tensor, fresh: WorldMemory) -> WorldMemory:
        """Replace rollout memory for finished batch elements (`done_mask: (B,) bool`)."""
        done_b = done_mask.to(torch.bool)
        new_z = None
        if self.z is not None:
            m = done_b.view(-1, 1, 1, 1)
            repl_z = fresh.z if fresh.z is not None else torch.zeros_like(self.z)
            new_z = torch.where(m, repl_z, self.z)

        new_state = None
        if self.state is not None:
            m = done_b.view(-1, 1)
            repl_s = fresh.state if fresh.state is not None else torch.zeros_like(self.state)
            new_state = torch.where(m, repl_s, self.state)

        return WorldMemory(
            z=new_z,
            state=new_state,
            pred_mem=_mask_pred_mem(self.pred_mem, done_b, fresh.pred_mem, self.n_agents),
            state_mem=_mask_state_mem(self.state_mem, done_b, fresh.state_mem),
            n_agents=self.n_agents,
        )


@dataclass
class StateStep:
    """Output of a single native-tick (`C_t = 1`) `BaseStateDynamics.step(...)` transition."""

    state: Tensor                       # (B, D_s) next normalized global state
    reward: Tensor                      # (B, N) per-agent step reward
    done: Tensor                        # (B,) termination probability in [0, 1]
    uncertainty: Tensor | None = None   # (B,) optional epistemic uncertainty for MOPO/COPlanner
    mem: Any = None                     # updated rolling (kvs, valid_mask)


@dataclass
class WorldStep:
    """Output of a single `BaseWorldModel.step(...)` interactive transition."""

    z_next: Tensor | None = None        # (B, N_render, S_z, D_z) denoised latent chunk
    frames: Tensor | None = None        # (B, N_render, C_t, 3, H, W) in [0, 1] (or state for state_only)
    state: Tensor | None = None         # (B, C_t, D_s) stacked ticks (or (B, 1, D_s) in state_only mode)
    reward: Tensor | None = None        # (B, N, C_t) (or (B, N, 1) in state_only mode)
    done: Tensor | None = None          # (B, C_t) (or (B, 1) in state_only mode)
    uncertainty: Tensor | None = None   # (B, C_t) (or (B, 1) in state_only mode)


class BaseCodec(nn.Module, ABC):
    """1/3: Frozen RGB <-> latent video compressor (never trained inside world-model runs)."""

    temporal_chunk: int   # video frames per latent chunk (4 for TAEHV, 1 for state_only)
    latent_tokens: int    # S_z spatial tokens per latent chunk
    latent_channels: int  # D_z channels per token

    @abstractmethod
    @torch.no_grad()
    def encode(self, pixels_or_state: Tensor) -> Tensor:
        """Encode `(..., T*C_t, 3, H, W)` in `[0, 1]` (or state) -> `(..., T, S_z, D_z)`."""

    @abstractmethod
    @torch.no_grad()
    def decode(self, z: Tensor) -> Tensor:
        """Decode `(..., T, S_z, D_z)` -> `(..., T*C_t, 3, H, W)` in `[0, 1]` (or state)."""


class BaseStateDynamics(nn.Module, ABC):
    """2/3: Optional Tier-2 Kyutai BeyondPixels native-tick (`C_t = 1`) state + reward simulator."""

    @abstractmethod
    def loss(
        self,
        state: Tensor,          # (B, L, D_s) native-tick normalized global state
        action_tokens: Tensor,  # (B, L, N, D) native-tick per-agent action tokens
        reward: Tensor,         # (B, L, N) per-agent rewards
        done: Tensor,           # (B, L) episode/round termination flags
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute native-tick Δstate flow-matching loss + reward/done + optional uncertainty loss."""

    @abstractmethod
    @torch.no_grad()
    def step(
        self,
        state_prev: Tensor,     # (B, D_s)
        action_tokens: Tensor,  # (B, N, D)
        mem: Any = None,
        *,
        steps: int = 8,
    ) -> StateStep:
        """Advance structured global game state by 1 native tick."""


class BaseWorldModel(PreTrainedModel, ABC):
    """3/3: Top-level HuggingFace `PreTrainedModel` with pure functional rollout API."""

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve custom per-layer initializations (AdaLN-Zero, GatedDeltaNet decay, StateEncoder)."""
        del module

    @abstractmethod
    def training_step(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Compute total training loss and scalar metrics dict on one sequence batch."""

    @abstractmethod
    @torch.no_grad()
    def init_memory(
        self,
        init_obs_or_z: Tensor | None = None,
        *,
        init_state: Tensor | None = None,
        is_latent: bool = False,
    ) -> WorldMemory:
        """Construct an initial pure `WorldMemory` from starting observation/latent and/or state."""

    @abstractmethod
    @torch.no_grad()
    def step(
        self,
        mem: WorldMemory,
        disc_action: Tensor,
        cont_action: Tensor,
        *,
        decode: bool = True,
        steps: int = 10,
        state_steps: int = 8,
        fixed_eps: Tensor | None = None,
        state_only: bool = False,
        render_agents: Sequence[int] | None = None,
        game_id: Tensor | None = None,
    ) -> tuple[WorldStep, WorldMemory]:
        """Pure functional transition returning `(WorldStep, next_mem)` without mutating `mem`."""
