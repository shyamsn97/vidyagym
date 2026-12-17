"""Score a one-clip MIRA rollout against the game, independent of decoder quality."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from vidyagym.train.wm.backbones.mira.world_model.config import LatentWorldModelConfig
from PIL import Image, ImageDraw, ImageFont

from examples.ror2.evaluate_mira import as_rgb, psnr, rollout
from examples.ror2.fit_mira_decoder import TileDecoder
from examples.ror2.overfit_mira import (
    CODEC,
    DATA,
    FPS,
    FRAMES,
    HW,
    PROMPT,
    CachedMira,
    action_batch,
    encode,
    read_clip,
    unpair,
)
from vidyagym.cli.wm import _write_mp4
from vidyagym.train.wm.codecs import ImageCodec


def score(replay, game):
    delta = (replay - game)[:, PROMPT:]
    frame_db = -10 * delta.square().flatten(2).mean(2).clamp_min(1e-12).log10()
    row, col = divmod(int(frame_db.argmin()), FRAMES - PROMPT)
    error = (
        replay[:, PROMPT:].mul(255).round() - game[:, PROMPT:].mul(255).round()
    ).abs()
    mismatch = (error != 0).any(dim=2)
    return dict(
        replay_db=psnr(replay, game),
        per_frame_db=frame_db.tolist(),
        worst_db=frame_db[row, col].item(),
        worst_row=row,
        worst_frame=col + PROMPT,
        mean_abs_error_8bit=error.mean().item(),
        max_error_8bit=int(error.max()),
        exact_pixel_fraction=1 - int(mismatch.sum()) / mismatch.numel(),
        nonmatching_pixels=mismatch.flatten(1).sum(1).tolist(),
        exact_frames=(~mismatch.flatten(2).any(dim=2)).sum(1).tolist(),
    )


def comparison(game, stock, fitted, t, seed):
    image = Image.new("RGB", (1152, 260), "#10161e")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    for i, (name, clip) in enumerate(
        [
            ("Game recording", game),
            ("MIRA + original decoder", stock),
            ("MIRA + one-clip decoder", fitted),
        ]
    ):
        draw.text((8 + i * 384, 6), name, font=font)
        image.paste(
            Image.fromarray(clip[t]).resize((384, 192), Image.Resampling.NEAREST),
            (i * 384, 34),
        )
    phase = "Prompt" if t < PROMPT else f"Generated {t - PROMPT + 1}/{FRAMES - PROMPT}"
    draw.text(
        (8, 232),
        f"{phase}   |   {t / FPS:.3f} s   |   seed {seed}",
        font=font,
        fill="#80e7d4",
    )
    return np.asarray(image)


def export(out, game, stock, fitted, metrics):
    game = as_rgb(game[0])
    old, new = as_rgb(stock[0]), as_rgb(fitted[0])
    frames = np.stack(
        [comparison(game, old, new, t, metrics["seeds"][0]) for t in range(FRAMES)]
    )
    for name, video in [("comparison", frames), ("generated", new[PROMPT:])]:
        if _write_mp4(out / f"{name}.mp4", video, fps=FPS) is None:
            raise RuntimeError("ffmpeg is required")
    # Lossless original-resolution predictions; mp4 compression affects visual checks.
    Image.fromarray(np.vstack(new[PROMPT:])).save(out / "generated_strip.png")
    i = metrics["worst_row"]
    worst = comparison(
        game,
        as_rgb(stock[i]),
        as_rgb(fitted[i]),
        metrics["worst_frame"],
        metrics["seeds"][i],
    )
    middle = frames[(FRAMES + PROMPT) // 2 - 1]
    include_worst = i != 0 or metrics["worst_frame"] not in (PROMPT, FRAMES - 1)
    rows = [frames[PROMPT], middle]
    if include_worst and metrics["max_error_8bit"]:
        rows.append(worst)
    Image.fromarray(np.vstack([*rows, frames[-1]])).save(out / "preview.png")


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(4)
    fit = json.loads((args.run / "fit.json").read_text())
    meta = json.loads((args.decoder / "decoder.json").read_text())
    codec = ImageCodec.from_checkpoint(CODEC, HW).eval()
    if fit["codec"] != codec.variant or meta["codec"] != codec.variant:
        raise ValueError("Training and replay encoders differ")
    net = CachedMira(LatentWorldModelConfig.model_validate(fit["model"]))
    net.load_state_dict(
        torch.load(args.run / "live.pt", weights_only=True, map_location="cpu")
    )
    net.to(args.device).eval()
    decoder = TileDecoder(binary=meta.get("binary", False)).eval()
    decoder.load_state_dict(
        torch.load(args.decoder / "decoder.pt", weights_only=True, map_location="cpu")
    )
    rgb, keys, look = read_clip(DATA)
    if hashlib.sha256(rgb.numpy().tobytes()).hexdigest() != meta["rgb_sha256"]:
        raise ValueError("Decoder was trained on a different sequence")
    prompt = encode(codec, rgb[:PROMPT])
    actions = action_batch(keys, look, len(args.seeds), args.device)
    noise = torch.stack(
        [
            torch.randn(
                (FRAMES - PROMPT) // 2,
                *prompt.shape[2:],
                generator=torch.Generator().manual_seed(s),
            )
            for s in args.seeds
        ]
    ).to(args.device)
    pred = rollout(
        net, prompt, actions, noise, full_history=not args.stream, steps=args.steps
    )
    tokens = unpair(pred)
    replay = decoder.decode(tokens)
    stock = codec.decode(tokens)
    if not torch.isfinite(pred).all() or not torch.isfinite(replay).all():
        raise FloatingPointError("Nonfinite rollout")
    # Future pixels are used for scoring and presentation only.
    real = encode(codec, rgb)
    game = rgb.permute(0, 3, 1, 2).float()[None] / 255
    clean = decoder.decode(unpair(real))
    metrics = score(replay, game)
    metrics.update(
        seeds=args.seeds,
        steps=args.steps,
        stream=args.stream,
        run=str(args.run),
        decoder=str(args.decoder),
        stock_replay_db=psnr(stock, game),
        decoder_only_db=psnr(clean, game),
        replay_vs_decoder_db=psnr(replay, clean),
        latent_rmse=(pred - real)[:, PROMPT // 2 :]
        .square()
        .flatten(1)
        .mean(1)
        .sqrt()
        .tolist(),
    )
    print({k: v for k, v in metrics.items() if k != "per_frame_db"}, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    export(args.out, game, stock, replay, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Positive step count required")
    evaluate(args)
