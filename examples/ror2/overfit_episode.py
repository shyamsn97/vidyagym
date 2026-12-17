"""Memorize G2 episode zero. Evaluate from a single image, never short windows.

python examples/ror2/overfit_episode.py --data dataset_g2 \
    --checkpoint train_drift_1212/one/checkpoint --out full_ep0
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import VisualWorldModel
from vidyagym.train.wm.trainer import _psnr_uint8


@torch.no_grad()
def simulate(model, first, disc, cont):
    """Only z[0] and actions cross this boundary. No time index or future timing."""
    if first.shape[1] != 1 or disc.shape[:2] != cont.shape[:2]:
        raise ValueError("Expected one initial image and paired controls")
    memory = model.init_memory(first, is_latent=True)
    predictions = []
    for t in range(disc.size(1)):
        out, memory = model.step(memory, disc[:, t], cont[:, t], decode=False)
        predictions.append(out.z_next)
    return torch.cat(predictions, 1)


def frames(x):
    return (x[0].permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()


def media(path, truth, reference, prediction, worst, fps):
    n, h, w, _ = truth.shape
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    video = []
    for i in range(n):
        side = Image.new("RGB", (w * 3, h + 28), "#121820")
        draw = ImageDraw.Draw(side)
        for col, (name, source) in enumerate(
            [
                ("Recording", truth),
                ("Codec reconstruction", reference),
                ("Prediction from frame 0", prediction),
            ]
        ):
            draw.text(
                (w * col + 8, 3), f"{name}  |  {i + 1}/{n}", font=font, fill="white"
            )
            side.paste(Image.fromarray(source[i]), (col * w, 28))
        video.append(np.asarray(side))
    picks = sorted({0, n // 2 - 1, worst, n - 1})
    Image.fromarray(np.vstack([video[i] for i in picks])).save(path / "comparison.png")
    if not _write_mp4(path / "comparison.mp4", np.stack(video), fps=fps):
        raise RuntimeError("ffmpeg failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--seconds", type=int, default=780)
    p.add_argument("--lr", type=float, default=8e-5)
    args = p.parse_args()
    torch.manual_seed(42)
    ds = VidyaDataset(args.data)
    ep = ds.read_episode(ds.episode_index_by_id(0), load_video=True)
    n = ep.n_transitions
    if not (
        ep.n_obs == n + 1
        and ep.valid.all()
        and not ep.done[:-1].any()
        and len(ep.agent_ids) == 1
    ):
        raise ValueError("Expected one contiguous single-player v2 episode")
    model = VisualWorldModel.from_pretrained(args.checkpoint).cuda().eval()
    # The shared cache drops observation zero, so encode this episode directly.
    pixels = torch.from_numpy(ep.pixels[:, 0]).permute(0, 3, 1, 2).cuda().float() / 255
    pixels = F.interpolate(
        pixels, size=model.config.frame_hw, mode="bilinear", align_corners=False
    )[None]
    z = model.codec.encode(pixels)
    disc = torch.from_numpy(ep.disc_action[:, 0]).cuda()[None]
    cont = torch.from_numpy(ep.cont_action[:, 0]).cuda()[None]
    truth, reference = frames(pixels[:, 1:]), frames(model.codec.decode(z[:, 1:]))
    stats = fit_sequences(args, model, z, disc, cont)
    del model
    restored = VisualWorldModel.from_pretrained(args.out / "checkpoint").cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        generated = simulate(restored, z[:, :1], disc, cont)
    rgb = frames(restored.codec.decode(generated))
    per_frame = [_psnr_uint8(a, b) for a, b in zip(rgb, reference, strict=True)]
    worst = int(np.argmin(per_frame))
    metrics = dict(
        episode=ep.episode_idx,
        seed=ep.seed,
        real_inputs=1,
        predictions=n,
        **stats,
        latent_mse=F.mse_loss(generated, z[:, 1:]).item(),
        codec_vs_game=_psnr_uint8(reference, truth),
        rollout_vs_game=_psnr_uint8(rgb, truth),
        rollout_vs_codec=_psnr_uint8(rgb, reference),
        worst_frame=worst + 1,
        worst_vs_codec=per_frame[worst],
        last_vs_codec=per_frame[-1],
        per_frame_vs_codec=per_frame,
    )
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False)
    )
    print({k: v for k, v in metrics.items() if not isinstance(v, list)}, flush=True)
    media(args.out, truth, reference, rgb, worst, int(ds.info["video_fps"]))


def fit_sequences(args, model, z, disc, cont):
    """Memorize equal-length sequences; select using uninterrupted replay."""
    if min(args.steps, args.seconds, args.lr) <= 0 or not math.isfinite(args.lr):
        raise ValueError("Use positive budgets and a finite positive learning rate")
    batch, n = disc.shape[:2]
    if z.shape[:2] != (batch, n + 1) or cont.shape[:2] != (batch, n):
        raise ValueError("Expected one more image than actions for each path")
    dt = z.new_full((batch, n), 1 / model.config.video_fps)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.out / "checkpoint"
    params = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0, fused=True
    )
    best = math.inf
    prev = z[:, 1:]
    start = time.monotonic()
    with (args.out / "curve.jsonl").open("w") as f:
        for step in range(args.steps + 1):
            frac = min(
                1.0, max(step / args.steps, (time.monotonic() - start) / args.seconds)
            )
            if step:
                model.train()
                model.codec.eval()
                optimizer.param_groups[0]["lr"] = (
                    args.lr
                    * min(1, step / 40)
                    * (0.02 + 0.98 * math.cos(frac * math.pi / 2) ** 2)
                )
                # Parallel practice on the whole timeline. Replace a growing
                # share of real inputs with the preceding update's detached guesses.
                use_pred = torch.rand(1, n - 1, 1, 1, device=z.device) < min(
                    0.8, frac * 1.6
                )
                rest = torch.where(use_pred, prev[:, :-1], z[:, 1:-1])
                x = torch.cat((z[:, :1], rest), 1)
                x = x + 0.05 * (1 - frac) * torch.randn_like(x)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(x, disc, cont, dt)
                    loss = F.mse_loss(pred, z[:, 1:])
                prev = pred.detach()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
            if step % 100 and step != 25 and frac < 1:
                continue
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                generated = simulate(model, z[:, :1], disc, cont)
            errors = (generated - z[:, 1:]).square().mean((0, 2, 3))
            score = errors.mean().item()
            if not math.isfinite(score):
                raise RuntimeError(f"Non-finite replay at step {step}")
            row = dict(
                step=step,
                seconds=time.monotonic() - start,
                rollout_mse=score,
                worst_mse=errors.max().item(),
                worst_frame=errors.argmax().item() + 1,
                last_mse=errors[-1].item(),
            )
            if step:
                row["train_mse"] = loss.item()
            print(json.dumps(row), file=f, flush=True)
            print(row, flush=True)
            if score < best:
                best, selected = score, step
                model.save_pretrained(checkpoint)
            if frac >= 1:
                break
    elapsed = time.monotonic() - start
    return dict(
        selected_step=selected,
        steps=step,
        seconds=elapsed,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    main()
