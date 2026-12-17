"""Shared camera features and view-local dynamics on frozen TAESD grids."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from vidyagym.train.wm.codecs import ImageCodec


class _SpatialBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.spatial = nn.MultiheadAttention(dim, heads, bias=False, batch_first=True)
        self.context = nn.Linear(dim, dim, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim, bias=False),
            nn.GELU(),
            nn.Linear(4 * dim, dim, bias=False),
        )

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        patches = self.norm(x)
        x = x + self.spatial(patches, patches, patches, need_weights=False)[0]
        # Cross-attention to a single allowed context token has weight one at
        # every patch. Combine its value and output maps into one projection.
        x = x + self.context(context).unsqueeze(1)
        return x + self.ffn(x)


class JointViews(nn.Module):
    """Process each (match, tick, view) independently until pooling by owner.

    The caller supplies grids from a frozen ImageCodec and projects only
    permitted owner/public information into each view's next-world context.
    """

    def __init__(self, *, frame_hw: tuple[int, int], dim: int, heads: int):
        super().__init__()
        if len(frame_hw) != 2 or any(v <= 0 or v % 32 for v in frame_hw):
            raise ValueError("Expected positive frame dimensions divisible by 32")
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError("Expected positive dim and heads, dim divisible by heads")
        rows, cols = (v // 32 for v in frame_hw)
        self.grid_shape = (rows * cols, ImageCodec.latent_channels)
        self.embed = nn.Linear(ImageCodec.latent_channels, dim, bias=False)
        self.row = nn.Parameter(torch.randn(rows, 1, dim) * 0.02)
        self.col = nn.Parameter(torch.randn(1, cols, dim) * 0.02)

        self.queries = nn.Parameter(torch.randn(4, dim))
        self.patch_norm = nn.LayerNorm(dim)
        self.pool = nn.MultiheadAttention(dim, heads, bias=False, batch_first=True)
        self.summary = nn.Linear(4 * dim, dim, bias=False)

        self.blocks = nn.ModuleList(_SpatialBlock(dim, heads) for _ in range(2))
        self.norm = nn.LayerNorm(dim)
        self.delta = nn.Linear(dim, ImageCodec.latent_channels, bias=False)
        # Start close to persistence without blocking first-step context gradients.
        nn.init.normal_(self.delta.weight, std=0.01 / dim**0.5)

    def _patches(self, z: Tensor) -> Tensor:
        if z.ndim != 5 or z.shape[-2:] != self.grid_shape:
            raise ValueError(f"Expected [B,T,V,S,C] with (S,C)={self.grid_shape}")
        positions = (self.row + self.col).flatten(0, 1)
        return self.embed(z.flatten(0, 2)) + positions

    def encode(self, z: Tensor, owners: Tensor, known: Tensor, n_agents: int) -> Tensor:
        """Mean over known cameras per owner, zero if absent: [B,T,A,D]."""
        if known.shape != z.shape[:3] or owners.shape != z.shape[2:3]:
            raise ValueError("Expected known [B,T,V] and owners [V]")
        masked = torch.where(known[..., None, None], z, 0.0)
        patches = self.patch_norm(self._patches(masked))
        queries = self.queries.expand(patches.size(0), -1, -1)
        pooled = self.pool(queries, patches, patches, need_weights=False)[0]
        views = self.summary(pooled.flatten(1)).unflatten(0, known.shape)

        shape = (*known.shape[:2], n_agents)
        sums = views.new_zeros((*shape, views.size(-1)))
        sums.index_add_(2, owners, torch.where(known[..., None], views, 0.0))
        counts = views.new_zeros(shape).index_add_(2, owners, known.to(views.dtype))
        return sums / counts.clamp_min(1).unsqueeze(-1)

    def predict(self, z: Tensor, context: Tensor) -> Tensor:
        """Update [B,T,V,S,64] grids from matching [B,T,V,D] contexts."""
        if context.shape != (*z.shape[:3], self.embed.out_features):
            raise ValueError("Expected one context [B,T,V,D] per grid")
        x = self._patches(z)
        context = context.flatten(0, 2)
        for block in self.blocks:
            x = block(x, context)
        return z + self.delta(self.norm(x)).reshape_as(z)
