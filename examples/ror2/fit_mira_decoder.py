"""Clip-specific RGB decoder for the single-sequence MIRA capacity test.

Fit only on frozen encoder outputs. No frame number, positions, action history,
predicted rollouts or inference noise seeds are supplied to this decoder.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from examples.ror2.overfit_mira import CODEC, DATA, HW, encode, read_clip, unpair
from vidyagym.train.wm.codecs import ImageCodec


def neighborhoods(tokens):
    """Each 32x32 RGB tile depends on a 3x3 neighborhood in one frame only."""
    grid = rearrange(tokens, "b t (h w) c -> (b t) c h w", h=HW[0] // 32)
    return F.unfold(grid, kernel_size=3, padding=1).transpose(1, 2).flatten(0, 1)


class TileDecoder(nn.Module):
    def __init__(self, *, binary=False):
        super().__init__()
        self.binary = binary
        self.net = nn.Sequential(
            nn.Linear(9 * ImageCodec.latent_channels, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 3 * 32 * 32),
        )

    def forward(self, patches):
        if self.binary:
            return 0.5 + 0.2 * self.net[-1](self.net[:-2](patches).sign())
        return 0.5 + 0.2 * self.net(patches)

    @torch.no_grad()
    def decode(self, tokens):
        x = neighborhoods(tokens)
        tiles = torch.cat([self(chunk) for chunk in x.split(720)])
        return rearrange(
            tiles,
            "(b t h w) (c p q) -> b t c (h p) (w q)",
            b=tokens.size(0),
            t=tokens.size(1),
            h=HW[0] // 32,
            p=32,
            q=32,
        ).clamp(0, 1)


def harden(decoder, patches, target, args, info):
    """Stabilize signs of learned features, then fit the linear RGB head.

    Use clean encoder inputs to define the bits, never rollout samples. The
    temporary sign targets are discarded; only shared network weights are saved.
    """
    hidden = decoder.net[:-2]
    with torch.no_grad():
        bits = hidden(patches).sign()
    opt = torch.optim.AdamW(hidden.parameters(), lr=0.0006, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.harden, eta_min=2e-5
    )
    for step in range(1, args.harden + 1):
        opt.zero_grad(set_to_none=True)
        noisy = patches + torch.randn_like(patches) * args.margin_noise
        margin = hidden(noisy) * bits
        loss = F.relu(0.45 - margin).square().mean()
        loss.backward()
        opt.step()
        schedule.step()
        if step % 500 == 0 or step == args.harden:
            print(
                "margin step",
                step,
                "noisy bit errors",
                int((margin <= 0).sum()),
                flush=True,
            )
    # The last layer is ordinary linear regression with more features than
    # samples. QR on CPU avoids normal equations and MPS precision issues.
    decoder.cpu()
    with torch.no_grad():
        features = hidden(patches.cpu()).sign().double()
        if not torch.equal(features, bits.cpu().double()):
            raise RuntimeError("Unstable features on clean inputs")
        y = (target.cpu().double() - 0.5) / 0.2
        weight = torch.linalg.lstsq(features, y, driver="gels").solution
        decoder.net[-1].weight.copy_(weight.T.float())
        decoder.net[-1].bias.zero_()
        decoder.binary = True
        error = (decoder(patches.cpu()) - target.cpu()).abs().max().item()
        if not error < 0.5 / 255:
            raise RuntimeError(
                f"Linear head did not reproduce training pixels: {error}"
            )
        info.update(
            binary=True,
            harden=args.harden,
            margin_noise=args.margin_noise,
            max_clean_error=error,
        )
        print("Maximum clean error before rounding", error, flush=True)


def fit(args):
    torch.set_num_threads(4)
    torch.manual_seed(73)
    rgb, _, _ = read_clip(DATA)
    codec = ImageCodec.from_checkpoint(CODEC, HW).eval()
    patches = neighborhoods(unpair(encode(codec, rgb))).to(args.device)
    target = rearrange(
        rgb.float() / 255, "t (h p) (w q) c -> (t h w) (c p q)", p=32, q=32
    ).to(args.device)
    decoder = TileDecoder().to(args.device)
    opt = torch.optim.AdamW(decoder.parameters(), lr=0.001, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(
        codec=codec.variant,
        rgb_sha256=hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
        parameters=sum(p.numel() for p in decoder.parameters()),
        seed=73,
        noise=args.noise,
        steps=args.steps,
        log=[],
    )
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        # Perturb the input for robustness to small latent prediction errors.
        x = patches + torch.randn_like(patches) * args.noise
        loss = F.mse_loss(decoder(x), target)
        loss.backward()
        opt.step()
        schedule.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            with torch.no_grad():
                mse = F.mse_loss(decoder(patches), target)
                if not torch.isfinite(mse):
                    raise FloatingPointError("Nonfinite decoder loss")
                record = dict(
                    step=step,
                    seconds=time.monotonic() - start,
                    clean_db=-10 * mse.log10().item(),
                    noisy_db=-10 * loss.log10().item(),
                )
            print(record, flush=True)
            info["log"].append(record)
    if args.harden:
        harden(decoder, patches, target, args, info)
    torch.save(decoder.cpu().state_dict(), args.out / "decoder.pt")
    (args.out / "decoder.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--noise", type=float, default=0.025)
    parser.add_argument(
        "--harden", type=int, default=0, help="Optional binary-feature training steps"
    )
    parser.add_argument("--margin-noise", type=float, default=0.10)
    args = parser.parse_args()
    if args.steps < 1 or min(args.noise, args.margin_noise, args.harden) < 0:
        parser.error("Invalid steps or noise")
    fit(args)
