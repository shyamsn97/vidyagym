"""Compare decoders on identical autoregressive MIRA predictions and matched controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from vidyagym.train.wm.backbones.mira.world_model.config import LatentWorldModelConfig
from PIL import Image, ImageDraw, ImageFont

from examples.ror2.mira_clips import load_clips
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
    pair,
    read_clip,
    unpair,
)
from examples.ror2.tune_frame_decoder import load_decoder
from vidyagym.cli.wm import _write_mp4
from vidyagym.train.wm.codecs import ImageCodec


def matched_inputs(prompt, keys, look, seeds, device):
    if prompt.shape[:2] != (1, PROMPT // 2):
        raise ValueError("Supply only the one-second prompt")
    if keys.ndim == 3 and len(keys) == 2:
        # All negative turns, then all positive turns, in matched seed order.
        keys, look = (x.repeat_interleave(len(seeds), 0) for x in (keys, look))
        actions = action_batch(keys, look, 2 * len(seeds), device)
    else:
        actions = action_batch(keys, look, 2 * len(seeds), device)
        # a_7 leads from the last prompt frame (7) into the first prediction (8).
        actions.key_presses[len(seeds) :, PROMPT - 1 :] = 0
        actions.mouse_movements[len(seeds) :, PROMPT - 1 :] = 0
    noise = torch.stack(
        [
            torch.randn(
                (FRAMES - PROMPT) // 2,
                *prompt.shape[2:],
                generator=torch.Generator().manual_seed(seed),
            )
            for seed in seeds
        ]
    )
    return actions, torch.cat([noise, noise]).to(device)


@torch.no_grad()
def rollout(net, prompt, actions, noise, *, full_history, steps):
    """Use only generated history after the prompt, even in full-history mode."""
    context = net.n_context_latents
    x = net.normalize_tokens(prompt).to(net.device).expand(len(noise), -1, -1, -1, -1)
    stride = net.action_temporal_downsampling
    cache = None
    for j in range(noise.shape[1]):
        # Default upstream streaming evicts one pair every step. Alternatively
        # rebuild the full cache to match the available history during fitting.
        start = 0 if full_history else j
        off = stride - 1
        a = net.action_encoder(
            actions.slice_time(start * stride + off, (j + context) * stride + off)
        )
        window = torch.cat([x[:, start:], noise[:, j : j + 1]], dim=1)
        window, cache = net.denoise_streaming(
            window,
            a,
            n_diffusion_steps=steps,
            noise_level=0.0,
            streaming_kv_caches=None if full_history else cache,
            schedule_type="linear",
        )
        x = torch.cat([x, window[:, -1:]], dim=1)
    return net.unnormalize_tokens(x.cpu())


def psnr(pred, target, *, start=PROMPT):
    mse = (pred[:, start:] - target[:, start:]).square().flatten(1).mean(1)
    return (-10 * mse.clamp_min(1e-12).log10()).tolist()


@torch.no_grad()
def refreshed_pairs(net, real, actions, noise, steps):
    """Diagnostic only: predict one pair at a time from the real prefix."""
    history = net.normalize_tokens(real).to(net.device)
    stride = net.action_temporal_downsampling
    off = stride - 1
    pairs = [history[:, : net.n_context_latents]]
    for j in range(noise.shape[1]):
        end = net.n_context_latents + j
        a = net.action_encoder(actions.slice_time(off, end * stride + off))
        window = torch.cat([history[:, :end], noise[:, j : j + 1]], dim=1)
        pred, _ = net.denoise_streaming(
            window,
            a,
            n_diffusion_steps=steps,
            noise_level=0.0,
            streaming_kv_caches=None,
            schedule_type="linear",
        )
        pairs.append(pred[:, -1:])
    return net.unnormalize_tokens(torch.cat(pairs, dim=1).cpu())


def as_rgb(frames):
    return (frames.permute(0, 2, 3, 1) * 255).round().byte().numpy()


def save_panels(out, panels, name="comparison"):
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    panels = [(label, as_rgb(clip)) for label, clip in panels]
    frames = []
    for t in range(FRAMES):
        canvas = Image.new("RGB", (4 * 320, 228), "#10161e")
        draw = ImageDraw.Draw(canvas)
        for i, (label, clip) in enumerate(panels):
            draw.text((i * 320 + 10, 7), label, font=font, fill="white")
            canvas.paste(
                Image.fromarray(clip[t]).resize((318, 160), Image.Resampling.BILINEAR),
                (i * 320, 34),
            )
        caption = (
            "Prompt"
            if t < PROMPT
            else f"Generated frame {t - PROMPT + 1} / {FRAMES - PROMPT}"
        )
        draw.text(
            (10, 200), f"{t / FPS:.3f} s    |    {caption}", font=font, fill="#80e7d4"
        )
        frames.append(np.asarray(canvas))
    if _write_mp4(out / f"{name}.mp4", np.stack(frames), fps=FPS) is None:
        raise RuntimeError("ffmpeg is required to export MP4")
    preview = "preview" if name == "comparison" else name
    Image.fromarray(np.vstack([frames[t] for t in (PROMPT, 23, 39)])).save(
        out / f"{preview}.png"
    )


def save_media(out, game, reference, replay, idle):
    save_panels(
        out,
        [
            ("Game recording", game),
            ("Codec reconstruction", reference),
            ("MIRA / recorded inputs", replay),
            ("MIRA / inputs off", idle),
        ],
    )
    if _write_mp4(out / "generated.mp4", as_rgb(replay[PROMPT:]), fps=FPS) is None:
        raise RuntimeError("ffmpeg is required to export MP4")


def fork_scores(negative, positive, game):
    """Check direction against both recorded futures, not just divergence."""
    metrics = {}
    for i, (name, prediction) in enumerate(
        [("negative", negative), ("positive", positive)]
    ):
        correct = psnr(prediction, game[i : i + 1])
        swapped = psnr(prediction, game[1 - i : 2 - i])
        metrics[name] = dict(
            correct_db=correct,
            swapped_db=swapped,
            correct_preferred=[a > b for a, b in zip(correct, swapped)],
            first_second_db=psnr(
                prediction[:, : PROMPT + FPS], game[i : i + 1, : PROMPT + FPS]
            ),
        )
    return metrics


@torch.no_grad()
def evaluate(
    args,
    *,
    build_model=CachedMira,
    load_codec=ImageCodec.from_checkpoint,
    load_tuned=load_decoder,
    predict=rollout,
):
    """Swap compatible components without changing the matched-noise scoring protocol."""
    torch.set_num_threads(4)
    info = json.loads((args.run / "fit.json").read_text())
    cfg = LatentWorldModelConfig.model_validate(info["model"])
    net = build_model(cfg, **info.get("layout", {}))
    net.load_state_dict(
        torch.load(
            args.run / f"{args.weights}.pt", map_location="cpu", weights_only=True
        )
    )
    net.to(args.device).eval()
    codec = load_codec(args.codec_checkpoint, HW).eval()
    if codec.variant != info["codec"]:
        raise ValueError("Codec mismatch")
    source = info.get("source", "ep0")
    if args.cache:
        clips = load_clips(args.cache)
        if clips["source"] != source or clips["codec"] != codec.variant:
            raise ValueError("Cached source or encoder does not match dynamics")
        real = pair(clips["tokens"], clips["grid"])
        keys, look = clips["keys"], clips["look"]
        game = clips["rgb"].permute(0, 1, 4, 2, 3).float() / 255
    elif source == "ep0":
        rgb, keys, look = read_clip(args.data)
        real = encode(codec, rgb)
        game = rgb.permute(0, 3, 1, 2).float()[None] / 255
    else:
        raise ValueError("Fork evaluation requires --cache")
    decode = load_tuned(codec, args.decoder) if args.decoder else codec.decode
    seeds = [0, 1, 2]
    prompt = real[:1, : PROMPT // 2]
    actions, noise = matched_inputs(prompt, keys, look, seeds, args.device)
    pred = predict(
        net, prompt, actions, noise, full_history=args.full_history, steps=args.steps
    )
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite predictions")
    targets = real.expand(2, -1, -1, -1, -1).repeat_interleave(len(seeds), 0)
    error = (pred - targets)[:, PROMPT // 2 :]
    replay, alternate = decode(unpair(pred)).chunk(2)
    reference = decode(unpair(real))
    kind = "full" if args.full_history else "stream"
    out = args.out or args.run / f"{args.weights}_{kind}_{args.steps}"
    metrics = dict(
        source=source,
        decoder=str(args.decoder) if args.decoder else "pretrained",
        seeds=seeds,
        steps=args.steps,
        weights=args.weights,
        full_history=args.full_history,
        last_frame_db=psnr(game[:, PROMPT - 1 : PROMPT].expand_as(game), game),
        codec_db=psnr(reference, game),
        latent_rmse=error.square().flatten(1).mean(1).sqrt().tolist(),
    )
    if source == "fork":
        metrics["turns"] = fork_scores(replay, alternate, game)
        save_panels(
            out,
            [
                ("Game / -72 degrees", game[0]),
                ("MIRA / -72 degrees", replay[0]),
                ("Game / +72 degrees", game[1]),
                ("MIRA / +72 degrees", alternate[0]),
            ],
        )
    else:
        metrics.update(
            replay_db=psnr(replay, game),
            idle_db=psnr(alternate, game),
            replay_vs_codec_db=psnr(replay, reference),
            replay_last_second_db=psnr(replay, game, start=FRAMES - FPS),
            replay_idle_mean_abs_delta=(replay[:, PROMPT:] - alternate[:, PROMPT:])
            .abs()
            .mean()
            .item(),
        )
        save_media(out, game[0], reference[0], replay[0], alternate[0])
    if args.decoder:
        original = codec.decode(unpair(real))
        frozen, other = codec.decode(unpair(pred)).chunk(2)
        metrics["pretrained_codec_db"] = psnr(original, game)
        metrics["pretrained_replay_db"] = psnr(frozen, game[:1])
        if source == "fork":
            metrics["pretrained_turns"] = fork_scores(frozen, other, game)
        save_panels(
            out,
            [
                ("Game recording", game[0]),
                ("Tuned / true latents", reference[0]),
                ("MIRA / frozen decoder", frozen[0]),
                ("MIRA / tuned decoder", replay[0]),
            ],
            "decoder_comparison",
        )
    if args.refreshed:
        # Isolate one-pair error from compounding drift. Never fed into replay.
        forced = refreshed_pairs(
            net, real[:1], actions.slice_batch(0, 1), noise[:1], args.steps
        )
        metrics["refreshed_seed0_db"] = psnr(decode(unpair(forced)), game[:1])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(out, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--decoder", type=Path, help="Optional tuned decoder.pt")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--codec-checkpoint", type=Path, default=CODEC)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--weights", choices=["ema", "live"], default="live")
    parser.add_argument("--full-history", action="store_true")
    parser.add_argument(
        "--refreshed",
        action="store_true",
        help="Also score isolated next-pair predictions (seed 0)",
    )
    args = parser.parse_args()
    if args.decoder and not args.out:
        parser.error("Use --out for a tuned decoder so the baseline is preserved")
    if args.steps < 1:
        parser.error("Positive denoising step count required")
    evaluate(args)
