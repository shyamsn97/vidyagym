"""Render the matched turn and four G2 clips from recorded poses, not future pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from examples.ror2.evaluate_pose import FORK, HORIZON, PAIR, SEEDS, load_pair
from examples.ror2.train_pose import DATA, load_g2
from examples.ror2.train_renderer import CODEC, HW
from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.train.wm.codecs import ImageCodec
from vidyagym.train.wm.pose_flow import wrap
from vidyagym.train.wm.renderer import PoseRenderer, RendererConfig


def fork_data(pair, context):
    prefix, _, future, _ = load_pair(pair)
    poses = torch.cat((prefix[-context:][None].expand(2, -1, -1), future[:, 1:]), 1)
    with np.load(pair, allow_pickle=False) as f:
        frames = torch.from_numpy(f["pixels"][:, FORK + 1 - context :]).permute(
            0, 1, 4, 2, 3
        )
    rgb = F.interpolate(
        frames.flatten(0, 1).float(), size=HW, mode="bilinear", align_corners=False
    )
    rgb = (
        rgb.reshape(2, context + HORIZON, 3, *HW)
        .round()
        .byte()
        .permute(0, 1, 3, 4, 2)
        .numpy()
    )
    # Both branches get exactly the same prompt, not just similar-looking resets.
    rgb[1, :context] = rgb[0, :context]
    return rgb, poses


def validation_data(data, context):
    episodes = load_g2(data, "val")
    ds = VidyaDataset(data, split="val")
    images, poses = [], []
    for idx, episode in episodes.items():
        row = ds.read_episode(
            ds.episode_index_by_id(idx), load_video=True, target_hw=HW
        )
        images.append(row.pixels[: context + HORIZON, 0])
        poses.append(episode.poses[: context + HORIZON])
    return np.stack(images), torch.stack(poses)


def horizontal_shift(rgb):
    """Background phase correlation, excluding the central avatar and the HUD."""
    h, w = rgb.shape[1:3]
    crop = (
        rgb[:, h // 6 : 11 * h // 24, 11 * w // 96 : -(11 * w // 96)]
        .astype(np.float32)
        .mean(-1)
    )
    height, width = crop.shape[-2:]
    window = np.hanning(height)[:, None] * np.hanning(width)
    spectra = np.fft.fft2((crop - crop.mean((1, 2), keepdims=True)) * window)
    product = spectra[1:] * spectra[:-1].conj()
    response = np.fft.ifft2(product / np.maximum(abs(product), 1e-8)).real
    # Reject FFT wrap-around peaks far beyond the 9-degree camera sweep.
    limit = w // 8
    shifts = np.arange(-limit, limit + 1)
    peaks = response[:, :, shifts].max(axis=1)
    raw = np.where(peaks.max(1) > 0, shifts[peaks.argmax(1)], 0)
    # Suppress isolated peaks as the occluding terrain crosses the background.
    # This filter is for offline measurement only; the generator never sees it.
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(raw, 1, mode="edge"), 3)
    return np.median(neighbors, axis=-1).astype(int)


def camera_check(recorded, rendered, poses):
    target, pred = horizontal_shift(recorded), horizontal_shift(rendered)
    turning = wrap(poses[1:, 3] - poses[:-1, 3]).rad2deg().abs().numpy() > 3
    # Never count a stationary or missing estimate as a directional match.
    direction = (
        float(np.mean((target[turning] * pred[turning]) > 0)) if turning.any() else None
    )
    actual = abs(target[turning]).sum()
    ratio = float(abs(pred[turning]).sum() / actual) if actual else None
    return dict(
        turn_ticks=int(turning.sum()),
        direction=direction,
        magnitude_ratio=ratio,
        passed=bool(
            direction is not None
            and direction >= 0.8
            and ratio is not None
            and 0.5 <= ratio <= 1.5
        ),
        shift_px=pred.tolist(),
    )


def quality(recorded, clip):
    gray = clip.astype(np.float32).mean(-1)
    mse = np.square(clip[1:].astype(np.float32) - recorded[1:]).mean((1, 2, 3))
    return dict(
        psnr_db=float((10 * np.log10(255**2 / np.maximum(mse, 1e-8))).mean()),
        late_horizontal_detail=float(abs(np.diff(gray[-8:], axis=2)).mean()),
        late_motion=float(abs(np.diff(gray[-9:], axis=0)).mean()),
    )


def media(path, rows, names):
    """Every row contains prompt endpoint plus 32 steps; never feed the codec column back."""
    w, h = 384, 192
    font = ImageFont.load_default(size=19)
    video = []
    for tick in range(HORIZON + 1):
        image = Image.new("RGB", (3 * w, len(rows) * (h + 34)), "#0d1824")
        draw = ImageDraw.Draw(image)
        for i, row in enumerate(rows):
            y = i * (h + 34)
            for j, (label, frames) in enumerate(
                zip(("Game", "Frozen codec", "Renderer"), row, strict=True)
            ):
                title = f"{names[i]}  |  {label}  |  " + (
                    f"+{tick}" if tick else "prompt"
                )
                draw.text((w * j + 8, y + 5), title, font=font, fill="white")
                image.paste(
                    Image.fromarray(frames[tick]).resize(
                        (w, h), Image.Resampling.BILINEAR
                    ),
                    (w * j, y + 34),
                )
        video.append(np.asarray(image))
    if _write_mp4(path.with_suffix(".mp4"), np.stack(video), fps=8) is None:
        raise RuntimeError("Failed to export video")
    Image.fromarray(np.vstack([video[8], video[32]])).save(path.with_suffix(".png"))


def decode(codec, z):
    return (codec.decode(z).permute(0, 1, 3, 4, 2) * 255).round().byte().cpu().numpy()


def refreshed_predictions(model, codec, pixels, poses, noise, steps, renoise=None):
    """One-step diagnostic: reset to a real prefix before each requested target."""
    n = model.cfg.context
    ticks = (1, 8, 16, 32)
    # Build independent windows ending *before* the target image.
    z = codec.encode(pixels[:, :-1])
    prompts = torch.cat([z[:, t - 1 : t - 1 + n] for t in ticks])
    paths = torch.cat([poses[:, t - 1 : t + n] for t in ticks])
    draws = torch.cat([noise[:, t - 1 : t] for t in ticks])
    device = model.mean.device
    if renoise is not None:
        renoise = torch.cat([renoise[:, t - 1 : t] for t in ticks]).to(device)
    result = model.rollout(
        prompts.to(device), paths.to(device), draws.to(device), steps, renoise=renoise
    )
    return ticks, decode(codec, result.cpu())[:, 0].reshape(
        len(ticks), len(poses), *HW, 3
    )


@torch.inference_mode()
def evaluate(args):
    checkpoint = torch.load(
        args.run / "renderer.pt", weights_only=True, map_location="cpu"
    )
    info = checkpoint["info"]
    out = args.output or args.run
    if args.output is not None:
        out.mkdir(parents=True, exist_ok=False)
    sampler = args.sampler or info.get("sampler", "euler")
    steps = (
        args.flow_steps
        if args.flow_steps is not None
        else info.get("self_forcing", {}).get("flow_steps", 10)
    )
    if steps < 1 or sampler not in ("euler", "renoise"):
        raise ValueError("Invalid sampling configuration")
    model = PoseRenderer(RendererConfig(**info["config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    codec = ImageCodec.from_checkpoint(args.codec_checkpoint, HW).eval()
    if info["codec"] != codec.variant or info["train_ids"] != list(range(12)):
        raise ValueError("Unexpected codec or training split")
    n = model.cfg.context
    pair_rgb, pair_pose = fork_data(args.pair, n)
    val_rgb, val_pose = validation_data(args.data, n)
    rgb = np.concatenate((pair_rgb, val_rgb))
    poses = torch.cat((pair_pose, val_pose))
    pixels = torch.from_numpy(rgb).permute(0, 1, 4, 2, 3).float() / 255
    # Encode only the real prefix for network inputs. Codec reference is computed separately.
    prompt = codec.encode(pixels[:, :n])
    ref = decode(codec, codec.encode(pixels[:, n - 1 :]))
    real = rgb[:, n - 1 :]
    # Three paired draws share noise within a seed; G2 and fixed-pose control use seed 0.
    indices = [0, 1] * len(SEEDS) + [2, 3, 4, 5, 0]
    conditions = poses[indices].clone()
    conditions[-1, n:] = conditions[-1, n - 1].clone()
    seeds = [s for s in SEEDS for _ in range(2)] + [0] * 5

    def draws(offset, *extra):
        return torch.stack(
            [
                torch.randn(
                    (HORIZON, *extra, *prompt.shape[2:]),
                    generator=torch.Generator().manual_seed(seed + offset),
                )
                for seed in seeds
            ]
        )

    noise = draws(0)
    # Match every intermediate draw across turns, controls and the refreshed path.
    renoise = draws(10_000, steps - 1) if sampler == "renoise" else None
    predicted = model.rollout(
        prompt[indices].to(args.device),
        conditions.to(args.device),
        noise.to(args.device),
        steps=steps,
        renoise=None if renoise is None else renoise.to(args.device),
    ).cpu()
    if not predicted.isfinite().all():
        raise RuntimeError("Nonfinite predicted latents")
    rendered = decode(codec, torch.cat((prompt[indices, -1:], predicted), 1))
    ticks, refreshed = refreshed_predictions(
        model,
        codec,
        pixels[:2],
        poses[:2],
        noise[:2],
        steps,
        None if renoise is None else renoise[:2],
    )
    # At step 1 both methods have exactly the same history.
    np.testing.assert_allclose(refreshed[0], rendered[:2, 1], atol=1, rtol=0)
    panels = []
    for i, tick in enumerate(ticks):
        panels.append(
            np.hstack((real[0, tick], ref[0, tick], refreshed[i, 0], rendered[0, tick]))
        )
    sheet = Image.new("RGB", (4 * 336, len(ticks) * 200), "#0d1824")
    draw = ImageDraw.Draw(sheet)
    for i, tick in enumerate(ticks):
        for j, name in enumerate(
            ("Game", "Frozen codec", "Real history: 1 step", "Generated history")
        ):
            draw.text(
                (j * 336 + 8, i * 200 + 5),
                f"+{tick}   {name}",
                fill="white",
                font=ImageFont.load_default(size=18),
            )
        sheet.paste(
            Image.fromarray(panels[i]).resize((4 * 336, 168)), (0, i * 200 + 32)
        )
    sheet.save(out / "history.png")
    calibration = [camera_check(real[i], ref[i], poses[i, n - 1 :]) for i in range(2)]
    wrong = [camera_check(real[i], ref[1 - i], poses[i, n - 1 :]) for i in range(2)]
    calibrated = all(r["passed"] for r in calibration) and not any(
        r["passed"] for r in wrong
    )
    paired = []
    for j, seed in enumerate(SEEDS):
        checks = [
            camera_check(real[i], rendered[2 * j + i], poses[i, n - 1 :])
            for i in range(2)
        ]
        paired.append(
            dict(
                seed=seed,
                left=checks[0],
                right=checks[1],
                passed=all(r["passed"] for r in checks),
            )
        )
        media(
            out / f"turn_seed{seed}",
            [(real[i], ref[i], rendered[2 * j + i]) for i in range(2)],
            ["Left", "Right"],
        )
    offset = 2 * len(SEEDS)
    media(
        out / "validation",
        [(real[i + 2], ref[i + 2], rendered[offset + i]) for i in range(4)],
        [f"Ep {i}" for i in range(12, 16)],
    )
    clips = {}
    for i, name in enumerate(("left", "right", "12", "13", "14", "15")):
        idx = i if i < 2 else offset + i - 2
        clips[name] = {
            k: quality(real[i], x)
            for k, x in (
                ("game", real[i]),
                ("codec", ref[i]),
                ("renderer", rendered[idx]),
                ("repeat", np.repeat(ref[i, :1], HORIZON + 1, axis=0)),
            )
        }
    report = dict(
        note="Rollouts use recorded poses, no future images or actions. Separate one-step diagnostic refreshes real history.",
        checkpoint=str(args.run / "renderer.pt"),
        sampler=sampler,
        flow_steps=steps,
        context=n,
        horizon=HORIZON,
        codec_checks=calibration,
        wrong_branch_checks=wrong,
        calibrated=calibrated,
        paired=paired,
        passed=sum(s["passed"] for s in paired) >= 2 if calibrated else None,
        history_check_mae={
            str(tick): dict(
                real_history=float(
                    abs(refreshed[i].astype(float) - real[:2, tick]).mean()
                ),
                generated_history=float(
                    abs(rendered[:2, tick].astype(float) - real[:2, tick]).mean()
                ),
            )
            for i, tick in enumerate(ticks)
        },
        seed0_quality=clips,
        seed0_left_right_mae=float(
            abs(rendered[0, 1:].astype(float) - rendered[1, 1:]).mean()
        ),
        seed0_left_fixed_mae=float(
            abs(rendered[0, 1:].astype(float) - rendered[-1, 1:]).mean()
        ),
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        "Calibration:",
        calibrated,
        "Paired:",
        [s["passed"] for s in paired],
        "Gate:",
        report["passed"],
    )
    print("Left seed 0:", clips["left"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="Fresh folder for a sampler comparison"
    )
    parser.add_argument("--pair", type=Path, default=PAIR)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--sampler", choices=("euler", "renoise"))
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
