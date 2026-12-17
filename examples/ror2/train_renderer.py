"""Train the isolated RoR2 pose-to-video renderer, without controls or validation frames."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from examples.ror2.train_pose import DATA, load_g2
from vidyagym.data import VidyaDataset
from vidyagym.train.wm.codecs import ImageCodec, precompute_latents
from vidyagym.train.wm.renderer import PoseRenderer, RendererConfig
from vidyagym.train.wm.self_forcing import RendererSelfForcing, SelfForcingConfig


HW = (96, 192)
SOURCE = Path("examples/ror2/train_joint_1213")
CODEC = SOURCE / "rgb/checkpoint"


def training_data(data, codec, cache):
    episodes = load_g2(data, "train")
    ds = VidyaDataset(data, split="train")
    shards = precompute_latents(ds, codec, cache, include_reset=True, device="cpu")
    latents = []
    for idx, episode in episodes.items():
        z = np.load(shards / f"ep_{idx:06d}.npy", allow_pickle=False)
        if z.shape != (
            len(episode.poses),
            1,
            codec.latent_tokens,
            codec.latent_channels,
        ):
            raise ValueError(
                f"Episode {idx}: need a reset-inclusive latent per observation"
            )
        latents.append(torch.from_numpy(z[:, 0]).float())
    return (
        torch.stack(latents),
        torch.stack([e.poses for e in episodes.values()]),
        list(episodes),
    )


def load_parent(path, ids, codec, latents):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    info = checkpoint["info"]
    if (
        info["train_ids"] != ids
        or ids != list(range(12))
        or info["codec"] != codec.variant
        or tuple(info["frame_hw"]) != HW
        or info["config"]["tokens"] != latents.size(2)
        or info["frames"] != latents.shape[0] * latents.shape[1]
    ):
        raise ValueError(
            "Parent codec, split or latent layout differs from training data"
        )
    return dict(config=info["config"], sha256=digest, model=checkpoint["model"])


def fit(args):
    if args.out.exists():
        raise ValueError("Use a fresh output directory")
    torch.set_num_threads(4)
    codec = ImageCodec.from_checkpoint(args.codec_checkpoint, HW)
    latents, poses, ids = training_data(args.data, codec, args.cache)
    parent = None
    if args.self_force_from:
        parent = load_parent(args.self_force_from, ids, codec, latents)
        if args.horizon + parent["config"]["context"] > latents.size(1):
            raise ValueError("Self-forcing window exceeds episode length")
    args.out.mkdir(parents=True)
    if args.device == "modal":
        from examples.ror2.renderer_modal import remote_fit

        weights, info = remote_fit(latents, poses, ids, codec.variant, args, parent)
    else:
        weights, info = train(latents, poses, ids, codec.variant, args, parent)
    torch.save(dict(info=info, model=weights), args.out / "renderer.pt")
    (args.out / "fit.json").write_text(json.dumps(info, indent=2))


def train(latents, poses, ids, variant, args, parent=None):
    """Shared optimization loop; no dataset files, video decoder or held-out inputs."""
    torch.manual_seed(args.seed)
    if parent is not None:
        return fine_tune(latents, poses, ids, variant, args, parent)
    config = RendererConfig(tokens=latents.size(2))
    net = PoseRenderer(config)
    net.fit_stats(latents, poses)
    net.to(args.device)
    latents, poses = latents.to(args.device), poses.to(args.device)
    cuda = latents.is_cuda
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.01, fused=cuda
    )
    info = dict(
        config=asdict(config),
        codec=variant,
        frame_hw=HW,
        parameters=sum(p.numel() for p in net.parameters()),
        train_ids=ids,
        frames=latents.shape[0] * latents.shape[1],
        seed=args.seed,
        max_steps=args.steps,
        max_seconds=args.seconds,
        device=torch.cuda.get_device_name() if cuda else args.device,
        precision="bf16 autocast" if cuda else "float32",
        batch=args.batch,
        lr=args.lr,
        log=[],
    )
    print(json.dumps(info), flush=True)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        # Select complete in-episode windows, never concatenate across resets.
        ep = torch.randint(len(ids), (args.batch, 1), device=args.device)
        first = torch.randint(
            latents.size(1) - config.context + 1, (args.batch, 1), device=args.device
        )
        ticks = first + torch.arange(config.context, device=args.device)
        lr = (
            args.lr
            * min(1, step / 40)
            * (0.6 + 0.4 * math.cos(math.pi * step / args.steps))
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            loss = net.loss(latents[ep, ticks], poses[ep, ticks])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        elapsed = time.monotonic() - start
        if (
            step == 1
            or step % 100 == 0
            or step == args.steps
            or elapsed >= args.seconds
        ):
            info["log"].append(dict(step=step, loss=value, seconds=elapsed))
            print(info["log"][-1], flush=True)
        if elapsed >= args.seconds:
            break
    info.update(updates=step, fit_seconds=elapsed)
    return net.cpu().state_dict(), info


def fine_tune(latents, poses, ids, variant, args, parent):
    cfg = SelfForcingConfig(
        horizon=args.horizon,
        flow_steps=args.flow_steps,
        score_updates=args.score_updates,
        generator_lr=args.lr,
        score_lr=args.score_lr,
    )
    ref = PoseRenderer(RendererConfig(**parent["config"]))
    ref.load_state_dict(parent["model"])
    trainer = RendererSelfForcing(ref.to(args.device), cfg)
    latents, poses = latents.to(args.device), poses.to(args.device)
    n = ref.cfg.context
    width = n + cfg.horizon
    info = dict(
        config=asdict(ref.cfg),
        codec=variant,
        frame_hw=HW,
        train_ids=ids,
        frames=latents.shape[0] * latents.shape[1],
        parameters=sum(p.numel() for p in ref.parameters()),
        parent_sha256=parent["sha256"],
        self_forcing=asdict(cfg),
        sampler="renoise",
        seed=args.seed,
        max_steps=args.steps,
        max_seconds=args.seconds,
        batch=args.batch,
        log=[],
        device=torch.cuda.get_device_name() if latents.is_cuda else args.device,
    )
    start = time.monotonic()
    generators = scores = 0
    while generators < args.steps:
        for i in range(cfg.score_updates + 1):
            if time.monotonic() - start >= args.seconds:
                break
            ep = torch.randint(len(ids), (args.batch, 1), device=args.device)
            first = torch.randint(
                latents.size(1) - width + 1, (args.batch, 1), device=args.device
            )
            ticks = first + torch.arange(width, device=args.device)
            # Do not even gather recorded latent targets from the rollout suffix.
            is_gen = i == cfg.score_updates
            loss, norm = trainer.update(
                latents[ep, ticks[:, :n]], poses[ep, ticks], generator_step=is_gen
            )
            if not is_gen:
                score_loss = loss
                scores += 1
                continue
            generators += 1
            entry = dict(
                step=generators,
                score_updates=scores,
                score_loss=score_loss,
                dmd_surrogate=loss,
                generator_grad_norm=norm,
                seconds=time.monotonic() - start,
            )
            info["log"].append(entry)
            if generators == 1 or generators % 10 == 0:
                print(entry, flush=True)
        if time.monotonic() - start >= args.seconds:
            break
    if not generators:
        raise TimeoutError("Time limit reached before the first generator update")
    info.update(
        updates=generators, score_updates=scores, fit_seconds=time.monotonic() - start
    )
    print("Self-forcing complete:", info["log"][-1], flush=True)
    return trainer.generator.cpu().state_dict(), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=SOURCE / "cache")
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--steps", type=int, help="Optimizer steps (generator updates for self-forcing)"
    )
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--lr", type=float)
    parser.add_argument(
        "--self-force-from",
        type=Path,
        metavar="RENDERER_PT",
        help="Post-train a frozen parent checkpoint with distribution matching",
    )
    parser.add_argument("--horizon", type=int, default=SelfForcingConfig.horizon)
    parser.add_argument("--flow-steps", type=int, default=SelfForcingConfig.flow_steps)
    parser.add_argument(
        "--score-updates", type=int, default=SelfForcingConfig.score_updates
    )
    parser.add_argument("--score-lr", type=float, default=SelfForcingConfig.score_lr)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = SelfForcingConfig.generator_lr if args.self_force_from else 0.0002
    if args.steps is None:
        args.steps = 50 if args.self_force_from else 1500
    if not all(
        math.isfinite(v) and v > 0
        for v in (
            args.steps,
            args.seconds,
            args.lr,
            args.batch,
            args.horizon,
            args.flow_steps,
            args.score_updates,
            args.score_lr,
        )
    ):
        parser.error("Limits, batch and learning rate must be positive")
    fit(args)
