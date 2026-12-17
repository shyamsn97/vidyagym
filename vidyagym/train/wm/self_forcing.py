"""Conditional Self Forcing for latent renderers (arXiv:2506.08009, Alg. 1, Eq. 3).

Use the causal parent as a reference denoiser, not a bidirectional video
teacher. The two denoisers see the same noisy generated clip, never a recorded
future image. All computations after the prompt use normalized latents.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F

from .renderer import LatentSampler


@dataclass(frozen=True)
class SelfForcingConfig:
    horizon: int = 8
    flow_steps: int = 4
    score_updates: int = 5
    generator_lr: float = 2e-6
    score_lr: float = 4e-7

    def __post_init__(self):
        if min(self.horizon, self.flow_steps, self.score_updates) < 1:
            raise ValueError("Expected positive rollout, denoising and score steps")
        if not all(isfinite(r) and r > 0 for r in (self.generator_lr, self.score_lr)):
            raise ValueError("Expected positive finite learning rates")


def dmd_loss(generated, noisy, tau, reference_v, fake_v):
    """Denoised-space DMD with a detached per-clip scale.

    For z_tau = tau*z + (1-tau)*eps, clean = z_tau + (1-tau)*v.
    The weighted reverse-KL direction is fake_clean - reference_clean.
    Compute it directly in FP32, avoiding score singularities near the endpoints.
    """
    with torch.no_grad():
        remaining = 1 - tau
        reference = noisy + remaining * reference_v.float()
        scale = (generated - reference).abs().mean((1, 2, 3), keepdim=True)
        direction = remaining * (fake_v.float() - reference_v.float())
        target = generated - direction / scale.clamp_min(1e-5)
    return 0.5 * F.mse_loss(generated, target)


class RendererSelfForcing:
    """Three independent weight sets, two optimizers, one frozen normalization."""

    def __init__(self, parent: LatentSampler, config: SelfForcingConfig):
        self.config = config
        self.generator = deepcopy(parent).train().requires_grad_(True)
        self.score = deepcopy(parent).train().requires_grad_(True)
        self.reference = parent.eval().requires_grad_(False)
        self.cuda = parent.mean.is_cuda
        self.generator_opt = torch.optim.AdamW(
            self.generator.parameters(),
            lr=config.generator_lr,
            weight_decay=0,
            fused=self.cuda,
        )
        self.score_opt = torch.optim.AdamW(
            self.score.parameters(), lr=config.score_lr, weight_decay=0, fused=self.cuda
        )

    def _sample(self, prompt, poses):
        b, _, s, d = prompt.shape
        k, steps = self.config.horizon, self.config.flow_steps
        draws = torch.randn(b, k, steps, s, d, device=prompt.device)
        # One random exit shared across the unroll, not a different depth per frame.
        exit_step = int(torch.randint(1, steps + 1, ()).item())
        return self.generator.sample_normalized(
            prompt,
            poses,
            draws[:, :, 0],
            steps,
            renoise=draws[:, :, 1:],
            exit_step=exit_step,
        )

    def loss(self, prompt, poses, *, generator_step):
        """Only a real visual prefix and the conditioning path cross the data boundary."""
        # Disable autocast's weight cache: a no-grad prefill must not poison
        # the gradient-enabled exit with detached casts of the same parameters.
        with (
            torch.set_grad_enabled(generator_step),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False
            ),
        ):
            generated = self._sample(prompt, poses)
        n = prompt.size(1)
        clean = (prompt - self.reference.mean) / self.reference.std
        # One corruption time per clip; the entire suffix is jointly scored.
        tau = torch.rand(len(prompt), 1, 1, 1, device=prompt.device) * 0.96 + 0.02
        eps = torch.randn_like(generated)
        noisy = eps.lerp(generated.detach(), tau)
        z = torch.cat((clean, noisy), 1)
        levels = z.new_ones(z.shape[:2])
        levels[:, n:] = tau[:, :, 0, 0]
        features = self.reference.features(poses)
        # A clean-past model receives only shifted generated frames after the
        # prefix, never recorded targets. Both scorers use the identical history.
        history = torch.cat((clean, generated.detach()), 1)
        # Match the reference's evaluation path during score subtraction.
        self.score.train(not generator_step)
        if not generator_step:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
                v = self.score.score_velocity(z, levels, features, history)
            return F.mse_loss(v[:, n:].float(), generated - eps)

        # Compare the near-identical models in FP32 on exactly the same input.
        with torch.no_grad():
            reference = self.reference.score_velocity(z, levels, features, history)
            fake = self.score.score_velocity(z, levels, features, history)
        return dmd_loss(generated, noisy, tau, reference[:, n:], fake[:, n:])

    def train_step(self, prompt, conditions):
        """One DMD cycle. Never consume recorded future images or update the state model."""
        prompt, conditions = prompt.detach(), conditions.detach()
        for _ in range(self.config.score_updates):
            score, _ = self.update(prompt, conditions, generator_step=False)
        loss, norm = self.update(prompt, conditions, generator_step=True)
        return dict(score_loss=score, generator_loss=loss, generator_grad_norm=norm)

    def update(self, prompt, poses, *, generator_step):
        net, opt = (
            (self.generator, self.generator_opt)
            if generator_step
            else (self.score, self.score_opt)
        )
        opt.zero_grad(set_to_none=True)
        loss = self.loss(prompt, poses, generator_step=generator_step)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite self-forcing loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item(), norm.item()
