"""Condition a shared MIRA DiT on one camera's query over the same public world."""

import torch
from torch import nn
from torch.nn import functional as F

from .renderer import LatentSampler
from .renderer_training import DiffusionForcing
from .reward import symlog


def view_conditions(records, owners):
    """[B,T,A,D] -> [B,V,T,A+E,D+F+2]; last columns mark owner and presence.

    Distinct feature ranges for player and entity rows. No slot embeddings:
    permuting the roster and remapping the camera owner preserves the query.
    """
    state, live = records["state"], records["present"]
    b, t, a, d = state.shape
    owners = torch.as_tensor(owners, device=state.device, dtype=torch.long)
    if owners.ndim != 1 or not len(owners) or ((owners < 0) | (owners >= a)).any():
        raise ValueError("Invalid camera owners")
    tags = F.one_hot(owners, a).bool()
    values = state
    if "entities" in records:
        items = records["entities"]
        values = torch.cat([F.pad(state, (0, items.size(-1))), F.pad(items, (d, 0))], 2)
        live = torch.cat([live, records["entity_exists"]], 2)
        tags = F.pad(tags, (0, items.size(2)))
    values = symlog(values.float().masked_fill(~live[..., None], 0))
    return torch.cat(
        [
            values[:, None].expand(-1, len(owners), -1, -1, -1),
            tags[None, :, None, :, None].expand(b, -1, t, -1, -1),
            live[:, None, :, :, None].expand(-1, len(owners), -1, -1, -1),
        ],
        -1,
    )


class CameraAttention(nn.Module):
    """A player-specific query reads all active records at the current tick only."""

    def __init__(self, width, dim, heads):
        super().__init__()
        self.embed = nn.Linear(width + 1, dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, features):
        b, t = features.shape[:2]
        x = features.flatten(0, 1)
        mask = ~x[..., -1].bool()
        tokens = self.embed(x[..., :-1])
        owner = (tokens * x[..., -2:-1]).sum(1, keepdim=True)
        context, _ = self.cross(
            owner, tokens, tokens, key_padding_mask=mask, need_weights=False
        )
        return (owner + context).reshape(b, t, -1)


class StateRenderer(LatentSampler, nn.Module):
    """One latent frame per simulation tick; state replaces MIRA's action embedding.

    The vendored MIRA backbone is only imported on construction.
    The backbone accepts the upstream DiffusionTransformer forward/KV contract.
    """

    def __init__(
        self,
        config,
        *,
        grid=None,
        channels=64,
        dim=512,
        layers=8,
        heads=8,
        kv_heads=2,
        conditioner=None,
        backbone=None,
    ):
        super().__init__()
        if grid is None:
            grid = tuple(side // 32 for side in config.frame_hw)
        if len(grid) != 2 or min(*grid, channels) < 1:
            raise ValueError("Expected a positive latent grid and channel count")
        self.grid = tuple(grid)
        self.context = config.context
        self.conditioner = (
            conditioner
            if conditioner is not None
            else CameraAttention(config.state_dim + config.entity_dim, dim, heads)
        )
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))
        self.bos = nn.Parameter(0.02 * torch.randn(*grid, channels))
        if backbone is None:
            from vidyagym.train.wm.backbones.mira.world_model.config import LatentWorldModelConfig
            from vidyagym.train.wm.backbones.mira.world_model.diffusion_transformer import DiffusionTransformer

            h, w = config.frame_hw
            stride = h // grid[0]
            if (grid[0] * stride, grid[1] * stride) != (h, w):
                raise ValueError("MIRA requires uniform spatial stride")
            fps = max(1, round(config.video_fps))
            cfg = LatentWorldModelConfig(
                actions=dict(valid_keys=[], source_fps=fps, target_fps=fps),
                video=dict(height=h, width=w, timesteps=config.context + 1, fps=fps),
                hidden_dim=dim,
                n_layers=layers,
                n_head=heads,
                n_kv_head=kv_heads,
                n_context_frames=config.context,
                time_attention_every=4,
                n_register_tokens=1,
                spatial_register=True,
                attention_gating=True,
                ada_attn_ln=True,
                use_clean_past=True,
                causal=True,
            )
            backbone = DiffusionTransformer(cfg, channels, 1, stride)
        self.backbone = backbone

    @torch.no_grad()
    def fit_stats(self, z):
        self.mean.copy_(z.float().mean())
        self.std.copy_(z.float().std(correction=0).clamp_min(1e-5))

    @staticmethod
    def features(conditions):
        return conditions

    def forward(self, z, u, features, past=None, *, clean=None):
        b, t = z.shape[:2]
        if features.shape[:2] != (b, t) or u.shape != (b, t):
            raise ValueError("Misaligned latent, time and state inputs")
        previous, kv = (
            (self.bos.expand(b, 1, -1, -1, -1), None) if past is None else past
        )
        grid = z.unflatten(2, self.grid)
        history = grid if clean is None else clean.unflatten(2, self.grid)
        shifted = torch.cat([previous, history[:, :-1]], dim=1)
        output = self.backbone(
            grid,
            self.conditioner(features),
            u[..., None, None, None],
            clean_past=shifted,
            kv_caches=kv,
            return_kv=clean is None,
        )
        if clean is not None:
            return output.flatten(2, 3), None
        velocity, new = output
        # MIRA returns only the newly computed keys. Retain the register at index 0.
        for i, pair in enumerate(new):
            if pair is None:
                continue
            if kv is not None:
                pair = tuple(
                    torch.cat([a, b], dim=1) for a, b in zip(kv[i], pair, strict=True)
                )
            if pair[0].size(1) > self.context + 1:
                pair = tuple(
                    torch.cat([x[:, :1], x[:, -self.context :]], 1) for x in pair
                )
            new[i] = pair
        return velocity.flatten(2, 3), (history[:, -1:], new)

    def past_prefix(self, history, kv, length):
        """Slice a cached clean-history pass to the exact prefix before frame ``length``."""
        if not 1 <= length <= history.size(1):
            raise ValueError("Prefix length out of bounds")
        start = max(1, length + 1 - self.context)
        sliced = []
        for pair in kv:
            if pair is None:
                sliced.append(None)
            elif start == 1:
                sliced.append(tuple(x[:, : length + 1] for x in pair))
            else:
                sliced.append(
                    tuple(
                        torch.cat((x[:, :1], x[:, start : length + 1]), 1)
                        for x in pair
                    )
                )
        return history[:, length - 1 : length].unflatten(2, self.grid), sliced

    def score_velocity(self, noisy, levels, features, clean):
        return self(noisy, levels, features, clean=clean)[0]

    def loss(self, z, conditions, *, objective=DiffusionForcing()):
        """The default keeps MIRA's independent times and clean shifted predecessor."""
        return objective(self, z, conditions)
