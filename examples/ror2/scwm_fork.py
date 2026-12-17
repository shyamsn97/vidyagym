"""Fit a single shared SCWM on both RoR2 turns. No branch ID or future images at inference."""

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from safetensors.torch import save

from examples.ror2.mira_clips import FPS, FRAMES, HW, PROMPT, load_clips, read_fork
from vidyagym.train.wm import (
    JointConfig,
    SelfForcingConfig,
    StateCentricWorldModel,
    StateRenderer,
)
from vidyagym.train.wm.pose_flow import pose_from_look, wrap
from vidyagym.train.wm.renderer_training import (
    DiffusionForcing,
    RolloutForcingConfig,
    post_train,
    rollout_force,
)


@dataclass(frozen=True)
class Budget:
    dynamics: int = 2000
    context: int = 160
    renderer: int = 4000
    dmd: int = 40


def fork_batch(recording, cache):
    clips = load_clips(cache)
    rgb, keys, look = read_fork(recording)
    if clips["source"] != "fork" or any(
        not torch.equal(clips[k], x)
        for k, x in (("rgb", rgb), ("keys", keys), ("look", look))
    ):
        raise ValueError("Fork recording and cached frames/commands differ")
    with np.load(recording) as data:
        xyz, direction = [
            torch.from_numpy(data[k][:, -FRAMES:]).float() for k in ("position", "look")
        ]
    poses = pose_from_look(xyz, direction)
    if not torch.allclose(poses[0, :PROMPT], poses[1, :PROMPT], atol=1e-5, rtol=0):
        raise ValueError("Steering branches must start at the same camera pose")
    # Both paths use the same origin; relative yaw avoids crossing the +/- pi seam.
    poses = poses - poses[:1, PROMPT - 1 : PROMPT]
    poses[..., 3:] = wrap(poses[..., 3:])
    poses[1, :PROMPT] = poses[0, :PROMPT]
    return (
        {
            "state": poses[:, :, None],
            "present": torch.ones(2, FRAMES, 1, dtype=torch.bool),
            "z": clips["tokens"][:, :, None].float(),
            "disc": keys[:, :, None, :1].long(),  # first button is W
            "cont": look[:, :, None, :1],  # yaw in degrees per command
            "valid": torch.ones(2, FRAMES - 1, dtype=torch.bool),
            "dt": torch.full((2, FRAMES - 1), 1 / FPS),
        },
        clips,
    )


def make_model(tiny=False, *, video=True):
    cfg = JointConfig(
        dim=32 if tiny else 512,
        heads=2 if tiny else 8,
        layers=1 if tiny else 4,
        state_dim=5,
        disc_names=["w"],
        disc_heads=[2],
        cont_names=["yaw"],
        context=FRAMES,
        frame_hw=HW,
        video_fps=FPS,
        outcome_mode="none",
    )
    size = dict(dim=128, layers=1, heads=2, kv_heads=1) if tiny else {}
    return StateCentricWorldModel(
        cfg, renderer=StateRenderer(cfg, **size) if video else None
    )


def segment(batch, start, stop):
    """Half-open observation slice and exactly the controls that connect it."""
    return {
        k: x[:, start : stop if k in {"state", "present", "z"} else stop - 1]
        for k, x in batch.items()
    }


def optimize(net, objective, steps, seconds, lr):
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, betas=(0.9, 0.99), fused=next(net.parameters()).is_cuda
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    start = time.monotonic()
    for i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=next(net.parameters()).is_cuda,
            cache_enabled=False,  # context sampling uses no_grad before the supervised pass
        ):
            loss = objective()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        value = loss.item()
        elapsed = time.monotonic() - start
        if i == 1 or i % 500 == 0 or i == steps or elapsed >= seconds:
            print(f"{i}/{steps}, loss={value:.6f}, seconds={elapsed:.1f}", flush=True)
        if elapsed >= seconds:
            break
    opt.zero_grad(set_to_none=True)
    return dict(steps=i, loss=value, seconds=elapsed, lr=lr)


def paired_noise(batch, seeds, *, renoise_steps=0):
    """A seed identifies a pair, never a branch. Preserve the original draw order."""
    device = batch["state"].device

    def paired(shape):
        draws = torch.stack([torch.randn(shape, generator=g) for g in generators])
        return draws.repeat(2, *([1] * len(shape))).to(device)

    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    h = FRAMES - PROMPT
    state = paired((h, 1, 5))
    visual = paired((h, 1, *batch["z"].shape[-2:]))
    extra = paired((h, renoise_steps, *visual.shape[-2:])) if renoise_steps else None
    return state, visual, extra


@torch.no_grad()
def predict(model, batch, *, seeds=(0, 1, 2), steps=10):
    """Predict poses once. Render generated vs recorded conditioning with identical draws."""
    seed = {
        k: batch[k][:1, :PROMPT].expand(
            2 * len(seeds), *batch[k][:1, :PROMPT].shape[1:]
        )
        for k in ("state", "present", "z")
    }
    actions = {
        k: batch[k].repeat_interleave(len(seeds), 0) for k in ("disc", "cont", "dt")
    }
    state_noise, z_noise, _ = paired_noise(batch, seeds)
    out = model.rollout(
        seed,
        actions,
        {"state": state_noise},
        steps=steps,
        views=[0],
        view_noise=z_noise,
        video_steps=steps,
    )
    oracle = model.condition(batch, [0])[:, 0].repeat_interleave(len(seeds), 0)
    oracle_z = model.renderer.rollout(
        seed["z"][:, :, 0], oracle, z_noise[:, :, 0], steps
    )
    return dict(
        state=out["state"][:, :, 0], generated=out["z"][:, :, 0], oracle=oracle_z
    )


def pack(tensors):
    return save({k: x.detach().cpu().contiguous() for k, x in tensors.items()})


@torch.no_grad()
def render_paths(model, batch, states, *, steps=10, stochastic=False, seeds=(0, 1, 2)):
    """Reuse frozen dynamics predictions across checkpoints; no future image inputs."""
    n = 2 * len(seeds)
    if states.shape != (n, FRAMES - PROMPT, 5):
        raise ValueError("Expected both pose trajectories for every seed")
    _, draws, extra = paired_noise(
        batch, seeds, renoise_steps=steps - 1 if stochastic else 0
    )
    prefix = batch["z"][:1, :PROMPT, 0].expand(n, -1, -1, -1)
    past = batch["state"][:1, :PROMPT, 0].expand(n, -1, -1)
    predicted = torch.cat((past, states), 1)
    recorded = batch["state"][:, :, 0].repeat_interleave(len(seeds), 0)
    poses = torch.cat((predicted, recorded), 0)[:, :, None]
    records = dict(
        state=poses, present=torch.ones_like(poses[..., 0], dtype=torch.bool)
    )
    cond = model.condition(records, [0])[:, 0]
    result = model.renderer.rollout(
        prefix.repeat(2, 1, 1, 1),
        cond,
        draws[:, :, 0].repeat(2, 1, 1, 1),
        steps,
        renoise=None if extra is None else extra.repeat(2, 1, 1, 1, 1),
    )
    generated, oracle = result.chunk(2)
    return dict(state=states, generated=generated, oracle=oracle)


def refine(batch, weights, states, stage, device, *, tiny=False):
    """Run just one renderer stage, with a fresh optimizer and frozen state paths."""
    torch.manual_seed(28)
    torch.set_float32_matmul_precision("high")
    model = make_model(tiny)
    model.renderer.load_state_dict(weights, strict=True)
    model.renderer.to(device)
    batch = {k: x.to(device) for k, x in batch.items()}
    states = states.to(device)
    z, conditions = model.renderer_batch(batch)
    info = dict(stage=stage, seed=28, seeds=[0, 1, 2], euler_steps=10, prompt=PROMPT)
    if stage == "diffusion":
        objective = DiffusionForcing(
            clean_probability=0.15, noise_probability=0.2, history_jitter=0.25
        )
        info["objective"] = asdict(objective)
        info["training"] = optimize(
            model.renderer,
            lambda: model.renderer.loss(z, conditions, objective=objective),
            1 if tiny else 5200,
            300,
            4e-5,
        )
    elif stage == "rollout-forcing":
        config = (
            RolloutForcingConfig(
                horizons=(1, 2),
                stage_steps=(1, 1),
                stage_weights=(1.0, 1.0),
                euler_steps=1,
                refresh_every=1,
                warmup_steps=0,
            )
            if tiny
            else RolloutForcingConfig(
                horizons=(4, 8, 16, 32),
                stage_steps=(240, 320, 320, 360),
                stage_weights=(1.0, 1.5, 2.0, 3.5),
                euler_steps=info["euler_steps"],
                refresh_every=8,
                lr=3e-5,
                min_lr=3e-6,
                warmup_steps=20,
                clean_anchor=0.25,
                grid_probability=0.5,
            )
        )
        model.renderer, info["training"] = rollout_force(
            model.renderer,
            z,
            conditions,
            prompt=PROMPT,
            config=config,
            seconds=10 if tiny else 320,
        )
    elif stage == "self-forcing":
        config = SelfForcingConfig(
            horizon=8, flow_steps=4, score_updates=1 if tiny else 5
        )
        model.renderer.eval()
        yield (
            "parent_stochastic.safetensors",
            pack(
                render_paths(
                    model, batch, states, steps=config.flow_steps, stochastic=True
                )
            ),
        )
        model.renderer, info["training"] = post_train(
            model.renderer,
            z,
            conditions,
            prompt=PROMPT,
            config=config,
            cycles=1 if tiny else 40,
            seconds=150,
        )
        yield (
            "stochastic.safetensors",
            pack(
                render_paths(
                    model, batch, states, steps=config.flow_steps, stochastic=True
                )
            ),
        )
    else:
        raise ValueError("Unknown renderer stage")
    model.renderer.eval()
    yield (
        "predictions.safetensors",
        pack(render_paths(model, batch, states, steps=info["euler_steps"])),
    )
    yield "renderer.safetensors", pack(model.renderer.state_dict())
    yield "fit.json", json.dumps(info, indent=2).encode()


def fit(batch, budget, device, *, tiny=False):
    """Yield artifacts before moving on to each subsequent bounded training stage."""
    torch.manual_seed(28)
    torch.set_float32_matmul_precision("high")
    model = make_model(tiny)
    model.dynamics.fit_stats([{k: x[i] for k, x in batch.items()} for i in (0, 1)])
    model.renderer.fit_stats(batch["z"])
    model.to(device)
    batch = {k: x.to(device) for k, x in batch.items()}
    info = dict(
        budget=asdict(budget),
        seed=28,
        cfg=model.config.to_dict(),
        params={
            k: sum(p.numel() for p in getattr(model, k).parameters())
            for k in ("dynamics", "renderer")
        },
    )
    print("Shared state, both turns", info["params"], flush=True)
    info["dynamics"] = optimize(
        model.dynamics, lambda: model.training_step(batch)[0], budget.dynamics, 60, 2e-4
    )

    # Random windows so detached state feedback covers turning as well as coasting.
    def context_loss():
        end = int(torch.randint(PROMPT + 4, FRAMES + 1, ()))
        return model.training_step(segment(batch, 0, end), self_force=3, steps=4)[0]

    info["context"] = optimize(model.dynamics, context_loss, budget.context, 35, 1e-5)
    model.dynamics.eval().requires_grad_(False)
    yield "dynamics.safetensors", pack(model.dynamics.state_dict())
    print("MIRA renderer with recorded poses", flush=True)
    z, cond = model.renderer_batch(batch)
    info["renderer"] = optimize(
        model.renderer, lambda: model.renderer.loss(z, cond), budget.renderer, 180, 1e-4
    )
    model.eval()
    eval_steps = 1 if tiny else 10
    yield "base_predictions.safetensors", pack(predict(model, batch, steps=eval_steps))
    yield "base.safetensors", pack(model.renderer.state_dict())
    yield "base.json", json.dumps(info, indent=2).encode()
    # DMD reads a real prompt only. The renderer supplies its own visual history.
    sf_cfg = SelfForcingConfig(horizon=8, flow_steps=4, score_updates=1 if tiny else 5)
    model.renderer, info["self_forcing"] = post_train(
        model.renderer,
        z,
        cond,
        prompt=PROMPT,
        config=sf_cfg,
        cycles=budget.dmd,
        seconds=100,
    )
    yield "sf_predictions.safetensors", pack(predict(model, batch, steps=eval_steps))
    yield "sf.safetensors", pack(model.renderer.state_dict())
    yield "fit.json", json.dumps(info, indent=2).encode()
