"""RoR2 memorization test with MIRA b6d49c53 and paired frame latents.

Run from the VidyaGym root with the bundled MIRA backbone.
Use G2 episode 0 or cached clips. No game state or reward inputs.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from einops import rearrange
from vidyagym.train.wm.backbones.mira.training.ema import ModelEMA
from vidyagym.train.wm.backbones.mira.training.lr_schedule import WarmupConstantCosineDecayLR
from vidyagym.train.wm.backbones.mira.world_model.actions_config import ActionConfig, ActionTensors
from vidyagym.train.wm.backbones.mira.world_model.config import LatentWorldModelConfig
from vidyagym.train.wm.backbones.mira.world_model.diffusion_transformer import DiffusionTransformer
from vidyagym.train.wm.backbones.mira.world_model.latent_world_model import LatentWorldModel
from vidyagym.train.wm.backbones.mira.world_model.layers.action_encoder import ActionEncoder
from torch import nn

from examples.ror2.mira_clips import (
    BUTTONS,
    CODEC,
    DATA,
    FPS,
    FRAMES,
    HW,
    PROMPT,
    load_clips,
    read_clip,
)
from vidyagym.train.wm.codecs import ImageCodec


def pair(z, grid):
    return rearrange(z, "b (t p) (h w) c -> b t h w (p c)", p=2, h=grid[0], w=grid[1])


def unpair(z):
    return rearrange(z, "b t h w (p c) -> b (t p) (h w) c", p=2)


def encode(codec, rgb):
    pixels = rgb.permute(0, 3, 1, 2).float()[None] / 255
    return pair(codec.encode(pixels), codec.grid_hw)


def action_batch(keys, look, batch, device):
    keys = keys.reshape(-1, FRAMES - 1, len(BUTTONS))
    look = look.reshape(-1, FRAMES - 1, 2)
    if len(keys) != len(look) or batch % len(keys):
        raise ValueError("Batch must contain the same number of copies of each clip")
    cfg = ActionConfig(valid_keys=list(BUTTONS), source_fps=FPS, target_fps=FPS)
    actions = ActionTensors(cfg, batch_size=batch)
    actions.key_presses = keys.to(device).repeat(batch // len(keys), 1, 1)
    actions.mouse_movements = look.to(device).repeat(batch // len(keys), 1, 1)
    actions.game_mouse_sensitivity = actions.game_mouse_sensitivity.to(device)
    return actions


class CachedMira(LatentWorldModel):
    """Latent-only adapter: replace upstream's mandatory RAE checkpoint loader.

    The frozen image codec runs once on CPU. The upstream DiT, action encoder,
    diffusion_loss, temporal indexing and denoise_streaming are unchanged.
    """

    def __init__(
        self,
        config,
        *,
        channels=64,
        spatial_stride=32,
        backbone=DiffusionTransformer,
        controls=ActionEncoder,
    ):
        nn.Module.__init__(self)
        self.config = config
        self.latent_mean, self.latent_std = config.latent_mean_std
        self.temporal_downsampling = 2
        self.spatial_downsampling = spatial_stride
        self.latent_dim = self.temporal_downsampling * channels
        self.n_context_frames = config.n_context_frames
        self.n_context_latents = self.n_context_frames // self.temporal_downsampling
        self.world_model = backbone(
            config,
            self.latent_dim,
            self.temporal_downsampling,
            self.spatial_downsampling,
        )
        self.action_encoder = controls(
            len(config.actions.valid_keys),
            config.hidden_dim,
            self.action_temporal_downsampling,
            dropout_prob=config.dropout_action_prob,
            learned_temporal_pool=config.learned_temporal_pool,
            key_field_names=config.actions.valid_keys,
        )
        self.bos = nn.Parameter(
            0.02
            * torch.randn(
                self.world_model.latent_height,
                self.world_model.latent_width,
                self.latent_dim,
            )
        )

    def train(self, mode=True):
        # LatentWorldModel.train also sets its embedded codec to eval.
        return nn.Module.train(self, mode)

    def forward(self, z, actions):
        off = self.action_temporal_downsampling - 1
        a = self.action_encoder(actions.slice_time(off, off + self.n_action_steps))
        return self.diffusion_loss(z, a)["loss_total"]


def make_config(z):
    return LatentWorldModelConfig(
        actions=ActionConfig(valid_keys=list(BUTTONS), source_fps=FPS, target_fps=FPS),
        video=dict(height=HW[0], width=HW[1], timesteps=FRAMES, fps=FPS),
        latent_mean_std=[z.mean().item(), z.std().item()],
        hidden_dim=512,
        n_layers=8,
        n_head=8,
        n_kv_head=2,
        time_attention_every=4,
        n_register_tokens=1,
        spatial_register=True,
        attention_gating=True,
        ada_attn_ln=True,
        learned_temporal_pool=True,
        use_clean_past=True,
        n_context_frames=PROMPT,
    )


def train(args, *, build_model=CachedMira):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(28)
    if args.cache:
        clips = load_clips(args.cache)
        source, variant = clips["source"], clips["codec"]
        keys, look = clips["keys"], clips["look"]
        z = pair(clips["tokens"], clips["grid"])
    else:
        rgb, keys, look = read_clip(args.data)
        codec = ImageCodec.from_checkpoint(args.codec_checkpoint, HW).eval()
        source, variant = "ep0", codec.variant
        z = encode(codec, rgb)
    cfg = make_config(z)
    stride = HW[0] // z.shape[2]
    if (z.shape[2] * stride, z.shape[3] * stride) != HW:
        raise ValueError("MIRA requires a uniform spatial stride")
    layout = dict(channels=z.shape[-1] // 2, spatial_stride=stride)
    if args.action_dropout is not None:
        cfg = cfg.model_copy(update={"dropout_action_prob": args.action_dropout})
    net = build_model(cfg, **layout)
    if args.warm_start:
        previous = json.loads((args.warm_start / "fit.json").read_text())
        if previous["codec"] != variant or previous["model"] != cfg.model_dump(
            mode="json"
        ):
            raise ValueError(
                "Warm start requires the same codec, model and clip statistics"
            )
        net.load_state_dict(
            torch.load(
                args.warm_start / "live.pt", map_location="cpu", weights_only=True
            )
        )
    net.to(args.device).train()
    actions = action_batch(keys, look, args.batch, args.device)
    z = net.normalize_tokens(z).to(args.device).repeat(args.batch // len(z), 1, 1, 1, 1)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.1
    )
    warmup = min(40, args.steps // 10)
    decay = args.steps - warmup if args.cosine else 0
    scheduler = WarmupConstantCosineDecayLR(
        opt, warmup_steps=warmup, constant_steps=0, decay_steps=decay, min_lr=1e-6
    )
    ema = ModelEMA(net, decay=0.9999)
    info = dict(
        model=cfg.model_dump(),
        codec=variant,
        layout=layout,
        source=source,
        episode=0 if source == "ep0" else None,
        frames=FRAMES,
        seed=28,
        batch=args.batch,
        warmup=warmup,
        lr=args.lr,
        decay_steps=decay,
        warm_start=str(args.warm_start) if args.warm_start else None,
        device=args.device,
        parameters=sum(p.numel() for p in net.parameters()),
        log=[],
    )
    print(info, flush=True)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = net(z, actions)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        ema.step()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at {step}")
        elapsed = time.monotonic() - start
        stop = step == args.steps or elapsed >= args.seconds
        if step == 1 or step % 100 == 0 or stop:
            info["log"].append(dict(step=step, loss=value, seconds=elapsed))
            print(info["log"][-1], flush=True)
        if stop:
            break
    torch.save(net.state_dict(), args.out / "live.pt")
    with ema.average_parameters():
        torch.save(net.state_dict(), args.out / "ema.pt")
    (args.out / "fit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--cache", type=Path, help="Frozen frame tokens from mira_clips"
    )
    parser.add_argument("--action-dropout", type=float, default=None)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seconds", type=int, default=360)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument(
        "--warm-start",
        type=Path,
        help="Load live weights only; restart optimizer and EMA",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cosine", action="store_true")
    args = parser.parse_args()
    if args.action_dropout is not None and not 0 <= args.action_dropout < 1:
        parser.error("Expected action dropout in [0, 1)")
    if min(args.steps, args.seconds, args.batch) < 1:
        parser.error("Positive steps, time limit and batch required")
    train(args)
