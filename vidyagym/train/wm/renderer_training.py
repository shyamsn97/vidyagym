"""Independent diffusion-forcing, rollout self-forcing and DMD stages."""

from dataclasses import asdict, dataclass
from math import cos, isfinite, pi
import time

import torch
from torch.nn import functional as F

from .self_forcing import RendererSelfForcing, SelfForcingConfig


@dataclass(frozen=True)
class DiffusionForcing:
    """Per-frame flow times. Defaults reproduce MIRA's uniform training loss.

    Endpoint mass exposes the model to clean context and pure-noise generation.
    Optional jitter only corrupts the shifted predecessor input, never the target.
    """

    clean_probability: float = 0.0
    noise_probability: float = 0.0
    history_jitter: float = 0.0

    def __post_init__(self):
        if not (
            0 <= self.clean_probability < 1
            and 0 <= self.noise_probability < 1 - self.clean_probability
            and isfinite(self.history_jitter)
            and self.history_jitter >= 0
        ):
            raise ValueError("Invalid endpoint probabilities or predecessor jitter")

    def __call__(self, renderer, z, conditions):
        clean = (z.float() - renderer.mean) / renderer.std
        noise = torch.randn_like(clean)
        u = torch.rand(z.shape[:2], device=z.device)
        span = 1 - self.clean_probability - self.noise_probability
        u = ((u - self.noise_probability) / span).clamp(0, 1)
        noisy = noise.lerp(clean, u[..., None, None])
        history = clean
        if self.history_jitter:
            scale = torch.rand_like(u)[..., None, None] * self.history_jitter
            history = clean + scale * torch.randn_like(clean)
        v = renderer.score_velocity(noisy, u, renderer.features(conditions), history)
        return F.mse_loss(v.float(), clean - noise)


@dataclass(frozen=True)
class RolloutForcingConfig:
    """Progressive generated-history self-forcing with exact inference KV caches."""

    horizons: tuple[int, ...] = (4, 8, 16, 32)
    stage_steps: tuple[int, ...] = (240, 320, 320, 360)
    stage_weights: tuple[float, ...] = (1.0, 1.5, 2.0, 3.5)
    euler_steps: int = 10
    refresh_every: int = 8
    lr: float = 3e-5
    min_lr: float = 3e-6
    warmup_steps: int = 20
    clean_anchor: float = 0.25
    grid_probability: float = 0.5

    def __post_init__(self):
        n = len(self.horizons)
        if (
            not n
            or len(self.stage_steps) != n
            or len(self.stage_weights) != n
            or any(h < 1 for h in self.horizons)
            or any(s < 1 for s in self.stage_steps)
            or any(not isfinite(w) or w <= 0 for w in self.stage_weights)
        ):
            raise ValueError("Expected aligned positive horizons, steps and weights")
        if self.euler_steps < 1 or self.refresh_every < 1 or self.warmup_steps < 0:
            raise ValueError("Expected positive sampler steps and refresh cadence")
        if not (
            isfinite(self.lr)
            and isfinite(self.min_lr)
            and 0 < self.min_lr <= self.lr
            and isfinite(self.clean_anchor)
            and self.clean_anchor >= 0
            and 0 <= self.grid_probability <= 1
        ):
            raise ValueError("Invalid learning rate, anchor weight or grid mix")


def _sample_flow_times(shape, device, euler_steps, grid_probability):
    continuous = torch.rand(shape, device=device)
    if grid_probability <= 0:
        return continuous
    grid = torch.randint(0, euler_steps, shape, device=device).float() / euler_steps
    if grid_probability >= 1:
        return grid
    pick = torch.rand(shape, device=device) < grid_probability
    return torch.where(pick, grid, continuous)


def rollout_history_loss(
    renderer,
    clean,
    generated,
    features,
    *,
    prompt,
    euler_steps,
    clean_anchor=0.25,
    grid_probability=0.5,
):
    """Exact u=1 KV-cached flow matching on generated (and optional clean) history."""
    horizon = generated.size(1)
    end = prompt + horizon
    b = clean.size(0)
    gen_hist = torch.cat((clean[:, :prompt], generated[:, :-1].detach()), 1)
    if clean_anchor > 0:
        hist = torch.cat((gen_hist, clean[:, : end - 1]), 0)
        target = clean[:, prompt:end].repeat(2, 1, 1, 1)
        feat = features[:, :end].repeat(2, 1, *([1] * (features.ndim - 2)))
    else:
        hist = gen_hist
        target = clean[:, prompt:end]
        feat = features[:, :end]
    ones = hist.new_ones(hist.size(0), hist.size(1))
    _, (_, full_kv) = renderer(hist, ones, feat[:, :-1])
    total = clean.new_zeros(())
    for i in range(horizon):
        t = prompt + i
        past = renderer.past_prefix(hist, full_kv, t)
        u = _sample_flow_times(
            (hist.size(0), 1), clean.device, euler_steps, grid_probability
        )
        eps = torch.randn_like(target[:, i : i + 1])
        noisy = eps.lerp(target[:, i : i + 1], u[..., None, None])
        v, _ = renderer(noisy, u, feat[:, t : t + 1], past)
        err = (v.float() - (target[:, i : i + 1] - eps)).square().mean((1, 2, 3))
        if clean_anchor > 0:
            step_loss = (
                err[:b].mean() + clean_anchor * err[b:].mean()
            ) / (1.0 + clean_anchor)
        else:
            step_loss = err.mean()
        total = total + step_loss
    return total / horizon


def rollout_force(
    renderer,
    z,
    conditions,
    *,
    prompt,
    config: RolloutForcingConfig,
    seconds,
):
    """Progressively train the renderer on its own generated history up to full rollout."""
    max_h = max(config.horizons)
    if (
        not 0 < prompt <= z.size(1) - max_h
        or conditions.shape[:2] != z.shape[:2]
        or prompt + max_h - 1 > renderer.context
    ):
        raise ValueError("Expected aligned frames and room for prompt plus max horizon")
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected positive training time budget")

    cuda = next(renderer.parameters()).is_cuda
    clean = (z.float() - renderer.mean) / renderer.std
    features = renderer.features(conditions)
    opt = torch.optim.AdamW(
        renderer.parameters(), lr=config.lr, betas=(0.9, 0.99), fused=cuda
    )
    total_planned = sum(config.stage_steps)
    weight_sum = sum(config.stage_weights)

    def lr_at(step):
        if config.warmup_steps and step <= config.warmup_steps:
            return config.lr * step / config.warmup_steps
        span = max(1, total_planned - config.warmup_steps)
        prog = min(1.0, max(0.0, (step - config.warmup_steps) / span))
        return config.min_lr + 0.5 * (config.lr - config.min_lr) * (1 + cos(pi * prog))

    start = time.monotonic()
    global_step = 0
    stages = []
    for horizon, max_steps, weight in zip(
        config.horizons, config.stage_steps, config.stage_weights, strict=True
    ):
        stage_start = time.monotonic()
        stage_budget = seconds * (weight / weight_sum)
        generated = None
        rollouts = 0
        rmse = None
        loss_val = float("nan")
        for s in range(1, max_steps + 1):
            if generated is None or (s - 1) % config.refresh_every == 0:
                renderer.eval()
                with (
                    torch.no_grad(),
                    torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=cuda, cache_enabled=False
                    ),
                ):
                    noise = torch.randn(
                        z.size(0),
                        horizon,
                        *z.shape[2:],
                        device=z.device,
                    )
                    generated = renderer.sample_normalized(
                        z[:, :prompt],
                        conditions[:, : prompt + horizon],
                        noise,
                        config.euler_steps,
                    ).float()
                rollouts += 1
                rmse = (
                    (generated - clean[:, prompt : prompt + horizon])
                    .square()
                    .flatten(1)
                    .mean(1)
                    .sqrt()
                    .tolist()
                )
            renderer.train()
            global_step += 1
            lr = lr_at(global_step)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cuda, cache_enabled=False
            ):
                loss = rollout_history_loss(
                    renderer,
                    clean,
                    generated,
                    features,
                    prompt=prompt,
                    euler_steps=config.euler_steps,
                    clean_anchor=config.clean_anchor,
                    grid_probability=config.grid_probability,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                renderer.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            loss_val = loss.item()
            stage_elapsed = time.monotonic() - stage_start
            total_elapsed = time.monotonic() - start
            if (
                s == 1
                or s % (config.refresh_every * 5) == 0
                or s == max_steps
                or stage_elapsed >= stage_budget
            ):
                print(
                    f"RF H={horizon} {s}/{max_steps} (total {global_step}) "
                    f"loss={loss_val:.5f} rmse={[round(x, 4) for x in rmse]} "
                    f"lr={lr:.2e} sec={total_elapsed:.1f}",
                    flush=True,
                )
            if stage_elapsed >= stage_budget:
                break
        stages.append(
            dict(
                horizon=horizon,
                steps=s,
                rollouts=rollouts,
                loss=loss_val,
                final_rollout_rmse=rmse,
                seconds=time.monotonic() - stage_start,
            )
        )
    opt.zero_grad(set_to_none=True)
    return renderer.eval(), dict(
        **asdict(config),
        total_steps=global_step,
        seconds=time.monotonic() - start,
        stages=stages,
    )


def post_train(
    renderer,
    z,
    conditions,
    *,
    prompt,
    config: SelfForcingConfig,
    cycles,
    seconds,
    trainer=RendererSelfForcing,
):
    """Run DMD on random suffixes. Pass the scorer only the actual prompt images."""
    if (
        not 0 < prompt <= z.size(1) - config.horizon
        or conditions.shape[:2] != z.shape[:2]
    ):
        raise ValueError("Expected aligned frames and room for prompt plus horizon")
    if cycles < 1 or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected positive post-training budgets")
    sf = trainer(renderer, config)
    start = time.monotonic()
    for i in range(1, cycles + 1):
        end = int(torch.randint(prompt + config.horizon, z.size(1) + 1, ()))
        metrics = sf.train_step(z[:, : end - config.horizon], conditions[:, :end])
        elapsed = time.monotonic() - start
        if i == 1 or i % 5 == 0 or elapsed >= seconds:
            print("Self-forcing cycle", i, metrics, elapsed, flush=True)
        if elapsed >= seconds:
            break
    return sf.generator.eval(), dict(
        **asdict(config), cycles=i, seconds=elapsed, **metrics
    )
