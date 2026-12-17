"""Pose-conditioned, single-camera flow renderer for frozen ImageCodec latents."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .codecs import ImageCodec
from .pose_flow import pose_delta
from .predictor import _Block as SpaceTimeBlock


@dataclass(frozen=True)
class RendererConfig:
    dim: int = 512
    heads: int = 8
    layers: int = 10
    context: int = 16
    tokens: int = 18

    def __post_init__(self):
        if (
            min(self.dim, self.heads, self.layers, self.tokens) < 1
            or self.dim % self.heads
            or self.context < 2
        ):
            raise ValueError("Invalid renderer dimensions or context")


class _PoseVelocity(nn.Module):
    """Frame-wise diffusion forcing; the only external condition is camera pose."""

    def __init__(self, cfg: RendererConfig):
        super().__init__()
        self.cfg = cfg
        d, c = cfg.dim, ImageCodec.latent_channels
        self.register_buffer("mean", torch.zeros(c))
        self.register_buffer("std", torch.ones(c))
        self.register_buffer("pose_mean", torch.zeros(12))
        self.register_buffer("pose_std", torch.ones(12))
        self.register_buffer("slopes", torch.logspace(-2, 0, cfg.heads))
        self.position = nn.Parameter(torch.randn(1, 1, cfg.tokens, d) * 0.02)
        self.input = nn.Linear(2 * c, d)
        self.pose = nn.ModuleList(nn.Linear(size, d) for size in (3, 4, 5))
        self.modulation = nn.Sequential(
            nn.Linear(14, d), nn.SiLU(), nn.Linear(d, 2 * d)
        )
        self.blocks = nn.ModuleList(SpaceTimeBlock(cfg) for _ in range(cfg.layers))
        self.cross = nn.ModuleList(
            nn.MultiheadAttention(d, cfg.heads, batch_first=True) for _ in self.blocks
        )
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def features(poses):
        if poses.ndim != 3 or poses.size(-1) != 5:
            raise ValueError("Expected [batch,time,5] camera poses")
        # Relative changes are local to the camera. Absolute angles are periodic.
        delta = pose_delta(poses[:, :-1], poses[:, 1:])
        angles = poses[..., 3:]
        return torch.cat(
            (poses[..., :3], angles.sin(), angles.cos(), F.pad(delta, (0, 0, 1, 0))), -1
        )

    @torch.no_grad()
    def fit_stats(self, z, poses):
        """Only training episodes, [episodes, frames, ...], including the reset."""
        for data, mean, std in (
            (z, self.mean, self.std),
            (self.features(poses), self.pose_mean, self.pose_std),
        ):
            values = data.flatten(0, -2)
            mean.copy_(values.mean(0))
            std.copy_(values.std(0, correction=0).clamp_min(1e-4))

    def forward(self, z, u, features, past=None):
        """Velocity at each input frame; return a new cache without mutating past."""
        b, t, s, _ = z.shape
        if s != self.cfg.tokens or u.shape != (b, t) or features.shape != (b, t, 12):
            raise ValueError("Misaligned renderer inputs")
        if past is None:
            prev, prev_u = torch.zeros_like(z[:, :1]), torch.zeros_like(u[:, :1])
            kv = [None] * len(self.blocks)
            n = 0
        else:
            prev, prev_u, kv = past
            n = kv[0][0].size(2)
        # The skip input is the *noised* predecessor in training, never a future frame.
        previous = torch.cat((prev, z[:, :-1]), 1)
        levels = torch.stack((u, torch.cat((prev_u, u[:, :-1]), 1)), -1)
        f = ((features - self.pose_mean) / self.pose_std).clamp(-6, 6)
        states = torch.stack(
            [
                embed(part)
                for embed, part in zip(self.pose, f.split((3, 4, 5), -1), strict=True)
            ],
            2,
        ).flatten(0, 1)
        scale, shift = (
            self.modulation(torch.cat((levels, f), -1)).unsqueeze(2).chunk(2, -1)
        )
        x = self.input(torch.cat((z, previous), -1)) + self.position
        idx = torch.arange(n + t, device=z.device)
        age = idx[n:, None] - idx[None, :]
        mask = (-self.slopes[:, None, None] * age).masked_fill(
            (age < 0) | (age >= self.cfg.context), -torch.inf
        )
        updated = []
        for block, cross, cache in zip(self.blocks, self.cross, kv, strict=True):
            x, new = block(x, scale, shift, mask, cache, self.cfg.context - 1)
            q = F.layer_norm(x.flatten(0, 1), (self.cfg.dim,))
            y, _ = cross(q, states, states, need_weights=False)
            x = x + y.reshape_as(x)
            updated.append(new)
        return self.out(x), (z[:, -1:], u[:, -1:], updated)

    def loss(self, z, poses):
        clean = (z - self.mean) / self.std
        noise = torch.randn_like(clean)
        u = torch.rand(clean.shape[:2], device=z.device)
        # Include clean history and pure-noise targets, as seen at generation time.
        u = (1.4 * u).clamp_max(1)
        u[:, 0] = 1
        u[:, -1] = 0
        noisy = noise.lerp(clean, u[..., None, None])
        velocity, _ = self(noisy, u, self.features(poses))
        return F.mse_loss(velocity[:, 1:], (clean - noise)[:, 1:])


class LatentSampler:
    """Euler and stochastic Self Forcing for a causal conditional velocity module.

    ``poses`` can also be structured frame conditions. ``features`` must be a
    causal, parameter-free transform; learned conditioning belongs in forward.
    """

    def score_velocity(self, noisy, levels, features, clean):
        """Default denoiser uses noisy predecessors; clean-past models override this."""
        return self(noisy, levels, features)[0]

    @torch.no_grad()
    def rollout(self, prompt, poses, noise, steps=10, *, renoise=None):
        """Supply [B,T,steps-1,S,C] fresh draws for the stochastic sampler."""
        z = self.sample_normalized(prompt, poses, noise, steps, renoise=renoise)
        return z * self.std + self.mean

    def sample_normalized(
        self, prompt, poses, noise, steps, *, renoise=None, exit_step=None
    ):
        """Autoregressive sampling, with one differentiable exit per generated frame.

        With fresh intermediate draws use Self Forcing Algorithm 1. Otherwise use
        the original Euler integrator. No gradient traverses the history cache.
        """
        b, start = prompt.shape[:2]
        stop = steps if exit_step is None else exit_step
        if (
            not start
            or not 1 <= stop <= steps
            or poses.shape[:2] != (b, start + noise.size(1))
            or noise.shape[:1] != (b,)
            or noise.shape[2:] != prompt.shape[2:]
            or not noise.size(1)
        ):
            raise ValueError(
                "Expected prompt, future noise and aligned conditions"
            )
        if renoise is not None and renoise.shape != (
            b,
            noise.size(1),
            steps - 1,
            *noise.shape[2:],
        ):
            raise ValueError("Expected one re-noising draw per intermediate step")
        features = self.features(poses)
        clean = (prompt - self.mean) / self.std
        with torch.no_grad():
            _, cache = self(clean, clean.new_ones(b, start), features[:, :start])
        generated = []
        for i in range(noise.size(1)):
            f = features[:, start + i : start + i + 1]
            x = noise[:, i : i + 1]
            with torch.no_grad():
                for j in range(stop - 1):
                    v, _ = self(x, x.new_full((b, 1), j / steps), f, cache)
                    if renoise is None:
                        x = x + v / steps
                    else:
                        estimate = x + (1 - j / steps) * v
                        x = renoise[:, i : i + 1, j].lerp(estimate, (j + 1) / steps)
            # At an early exit predict the clean endpoint, not a partial Euler step.
            u = (stop - 1) / steps
            v, _ = self(x, x.new_full((b, 1), u), f, cache)
            x = x + (v / steps if stop == steps else (1 - u) * v)
            generated.append(x)
            with torch.no_grad():
                # The cache includes a direct predecessor skip as well as K/V.
                _, cache = self(x.detach(), x.new_ones(b, 1), f, cache)
        return torch.cat(generated, 1)


class PoseRenderer(LatentSampler, _PoseVelocity):
    """Single-camera specialization of the conditional latent sampler."""
