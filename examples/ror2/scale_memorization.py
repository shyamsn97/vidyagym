"""Scale uninterrupted full-episode memorization across 4, 8, and 16 RoR2 episodes.

Uses the exact same 34.35M VisualWorldModel (no motion prior, no diffusion) and
trains strictly from scratch on only the selected N episodes:
  Phase 1: fast 1-step teacher forcing on random 16-frame clips from those N
           episodes so random weights learn visual identity (train MSE ~0.01).
  Phase 2: full-timeline parallel scheduled sampling over all N complete
           184-frame trajectories, selecting the best checkpoint by
           uninterrupted simulation from observation 0.

python -m examples.ror2.scale_memorization \
    --data /mnt/vidyagym/wm_g2_backup/dataset_g2 \
    --cache /mnt/vidyagym/taesd_full_cache \
    --out /mnt/vidyagym/wm_scale_1212/n4 \
    --episodes 4 --warmup-steps 1000 --steps 1000 --batch-size 2 --seconds 600
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from examples.ror2.overfit_episode import frames, media, simulate
from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import ImageCodec, VisualWorldModel
from vidyagym.train.wm.trainer import _psnr_uint8


def scheduled_sampling_prob(
    frac: float, ramp_end: float = 0.5, max_p: float = 0.85, start_p: float = 0.0
) -> float:
    """Linearly ramp self-fed prediction probability from start_p to max_p over [0, ramp_end]."""
    if frac <= 0.0:
        return start_p
    if frac >= ramp_end:
        return max_p
    return start_p + (max_p - start_p) * (frac / ramp_end)


def balanced_batches(n_episodes: int, batch_size: int, steps: int, seed: int = 42) -> list[list[int]]:
    """Cycle through shuffled permutations so every episode gets equal updates."""
    if n_episodes < 1 or batch_size < 1 or steps < 1:
        raise ValueError("n_episodes, batch_size, and steps must be positive")
    eff_bs = min(batch_size, n_episodes)
    rng = np.random.default_rng(seed)
    pool: list[int] = []
    batches: list[list[int]] = []
    for _ in range(steps):
        while len(pool) < eff_bs:
            pool.extend(rng.permutation(n_episodes).tolist())
        batches.append(pool[:eff_bs])
        del pool[:eff_bs]
    return batches


@torch.no_grad()
def load_or_encode_full_episodes(
    ds: VidyaDataset,
    codec: ImageCodec,
    cache_dir: Path,
    episode_ids: list[int],
    *,
    encode_ids: list[int] | None = None,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode and cache all n_obs frames (including obs[0]) per episode."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    expected_meta = {
        "codec": codec.variant,
        "frame_hw": list(codec.frame_hw),
        "includes_obs0": True,
    }
    valid_cache = False
    if meta_path.is_file():
        try:
            valid_cache = json.loads(meta_path.read_text()) == expected_meta
        except Exception:
            valid_cache = False
    if not valid_cache:
        for stale in cache_dir.glob("ep_*.npz"):
            stale.unlink()
        meta_path.write_text(json.dumps(expected_meta, indent=2))

    to_prepare = encode_ids if encode_ids is not None else episode_ids
    for ep_id in to_prepare:
        dst = cache_dir / f"ep_{ep_id:06d}.npz"
        if dst.is_file():
            continue
        ep = ds.read_episode(ds.episode_index_by_id(ep_id), load_video=True)
        if not (ep.n_obs == ep.n_transitions + 1 and ep.valid.all() and not ep.done[:-1].any() and len(ep.agent_ids) == 1):
            raise ValueError(f"Episode {ep_id} is not a contiguous single-player v2 episode")
        px = torch.from_numpy(ep.pixels[:, 0]).permute(0, 3, 1, 2).to(device).float() / 255.0
        px = F.interpolate(px, size=codec.frame_hw, mode="bilinear", align_corners=False)[None]
        z_ep = codec.encode(px)[0].cpu().numpy().astype(np.float16)
        np.savez_compressed(dst, latents=z_ep)

    zs, discs, conts = [], [], []
    for ep_id in episode_ids:
        ep = ds.read_episode(ds.episode_index_by_id(ep_id), load_video=False)
        if not (ep.n_obs == ep.n_transitions + 1 and ep.valid.all() and not ep.done[:-1].any() and len(ep.agent_ids) == 1):
            raise ValueError(f"Episode {ep_id} is not a contiguous single-player v2 episode")
        with np.load(cache_dir / f"ep_{ep_id:06d}.npz") as arc:
            z_arr = arc["latents"]
        if len(z_arr) != ep.n_obs:
            raise ValueError(f"Cached latents length mismatch for episode {ep_id}")
        zs.append(torch.from_numpy(z_arr))
        discs.append(torch.from_numpy(ep.disc_action[:, 0]))
        conts.append(torch.from_numpy(ep.cont_action[:, 0]))
    return (
        torch.stack(zs).to(device=device, dtype=torch.bfloat16),
        torch.stack(discs).to(device=device),
        torch.stack(conts).to(device=device),
    )


@torch.no_grad()
def evaluate_all_latents(model: VisualWorldModel, z: torch.Tensor, disc: torch.Tensor, cont: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """Run uninterrupted full-episode rollout from obs[0] for every episode."""
    preds = []
    for start in range(0, z.size(0), chunk):
        end = min(start + chunk, z.size(0))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(simulate(model, z[start:end, :1].float(), disc[start:end], cont[start:end]))
    return torch.cat(preds, dim=0)


def warmup_one_step(
    model: VisualWorldModel,
    z: torch.Tensor,
    disc: torch.Tensor,
    cont: torch.Tensor,
    *,
    steps: int,
    batch_size: int = 8,
    clip_len: int = 16,
    lr: float = 3e-4,
) -> dict:
    """Phase 1: pure 1-step teacher forcing on random clips from ONLY these N episodes."""
    if steps <= 0:
        return {"warmup_steps": 0, "warmup_seconds": 0.0, "warmup_final_mse": None}
    n_eps, n_steps = disc.shape[:2]
    max_start = n_steps - clip_len
    if max_start < 0:
        raise ValueError(f"clip_len={clip_len} exceeds episode length {n_steps}")
    dt_clip = torch.full((batch_size, clip_len), 1.0 / model.config.video_fps, device=z.device, dtype=torch.float32)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    gen = torch.Generator(device=z.device).manual_seed(42)
    offsets = torch.arange(clip_len, device=z.device)[None, :]
    t0 = time.monotonic()
    last_loss = math.inf

    for step in range(1, steps + 1):
        model.train()
        model.codec.eval()
        frac = step / steps
        opt.param_groups[0]["lr"] = lr * min(1.0, step / 30.0) * (0.2 + 0.8 * math.cos(frac * math.pi / 2.0) ** 2)
        ep_ix = torch.randint(n_eps, (batch_size,), generator=gen, device=z.device)[:, None]
        starts = torch.randint(max_start + 1, (batch_size,), generator=gen, device=z.device)[:, None]
        t_ix = starts + offsets
        x = z[ep_ix, t_ix].float()
        y = z[ep_ix, t_ix + 1].float()
        x_noisy = x + 0.04 * torch.randn_like(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = model(x_noisy, disc[ep_ix, t_ix], cont[ep_ix, t_ix], dt_clip)
            loss = F.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        last_loss = loss.item()
        if step in (1, 100, steps) or step % 250 == 0:
            print(f"n={n_eps} warmup step={step}/{steps} t={time.monotonic() - t0:.1f}s mse={last_loss:.5f}", flush=True)

    return {
        "warmup_steps": steps,
        "warmup_seconds": time.monotonic() - t0,
        "warmup_final_mse": last_loss,
    }


def fit_multi_episodes(
    model: VisualWorldModel,
    z: torch.Tensor,
    disc: torch.Tensor,
    cont: torch.Tensor,
    out_dir: Path,
    *,
    warmup_steps: int,
    warmup_lr: float,
    steps: int,
    batch_size: int,
    lr: float,
    seconds: int,
    eval_every: int = 200,
    p_start: float = 0.0,
) -> dict:
    """Train from scratch on N complete episodes: 1-step warmup + full-timeline scheduled sampling."""
    if min(steps, batch_size, seconds) < 1 or lr <= 0 or not math.isfinite(lr):
        raise ValueError("Expected positive steps, batch_size, seconds and finite positive lr")
    n_eps, n_steps = disc.shape[:2]
    eff_bs = min(batch_size, n_eps)
    dt_batch = torch.full((eff_bs, n_steps), 1.0 / model.config.video_fps, device=z.device, dtype=torch.float32)

    out_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = out_dir / "checkpoint"
    torch.cuda.reset_peak_memory_stats()

    warm_stats = warmup_one_step(model, z, disc, cont, steps=warmup_steps, lr=warmup_lr)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    batches = balanced_batches(n_eps, eff_bs, steps, seed=42)

    prev = z[:, 1:].clone()
    best = math.inf
    selected = 0
    start = time.monotonic()

    with (out_dir / "curve.jsonl").open("w") as log:
        for step in range(steps + 1):
            frac = min(1.0, max(step / steps, (time.monotonic() - start) / seconds))
            p_pred = scheduled_sampling_prob(frac, start_p=p_start)
            if step:
                model.train()
                model.codec.eval()
                optimizer.param_groups[0]["lr"] = (
                    lr * min(1.0, step / 40.0) * (0.02 + 0.98 * math.cos(frac * math.pi / 2.0) ** 2)
                )
                idx = batches[step - 1]
                zb = z[idx].float()
                pb = prev[idx].float()
                use_pred = torch.rand(eff_bs, n_steps - 1, 1, 1, device=z.device) < p_pred
                rest = torch.where(use_pred, pb[:, :-1], zb[:, 1:-1])
                x = torch.cat((zb[:, :1], rest), dim=1)
                x = x + 0.05 * (1.0 - frac) * torch.randn_like(x)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, _ = model(x, disc[idx], cont[idx], dt_batch)
                    loss = F.mse_loss(pred, zb[:, 1:])
                prev[idx] = pred.detach().to(prev.dtype)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()

            should_eval = step in (0, 50, 1000, steps) or step % eval_every == 0 or frac >= 1.0
            if not should_eval:
                continue

            model.eval()
            generated = evaluate_all_latents(model, z, disc, cont)
            per_ep_frame = (generated - z[:, 1:].float()).square().mean((2, 3))
            per_ep = per_ep_frame.mean(dim=1)
            score = per_ep.mean().item()
            if not math.isfinite(score):
                raise RuntimeError(f"Non-finite rollout MSE at step {step}")
            row = {
                "step": step,
                "seconds": round(time.monotonic() - start, 2),
                "p_pred": round(p_pred, 3),
                "rollout_mse": score,
                "ep0_mse": per_ep[0].item(),
                "worst_ep": int(per_ep.argmax().item()),
                "worst_ep_mse": per_ep.max().item(),
                "last_frame_mse": per_ep_frame[:, -1].mean().item(),
            }
            if step:
                row["train_mse"] = loss.item()
            print(json.dumps(row), file=log, flush=True)
            print(f"n={n_eps}", row, flush=True)
            if score < best:
                best, selected = score, step
                model.save_pretrained(checkpoint)
            if frac >= 1.0:
                break

    elapsed = time.monotonic() - start
    return {
        **warm_stats,
        "steps": step,
        "selected_step": selected,
        "batch_size": eff_bs,
        "passes_per_episode": round(step * eff_bs / n_eps, 1),
        "fit_seconds": elapsed,
        "total_train_seconds": warm_stats["warmup_seconds"] + elapsed,
        "peak_training_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def save_grid_media(path: Path, episode_ids: list[int], truths: dict[int, np.ndarray], preds: dict[int, np.ndarray], fps: int) -> None:
    """Save a 2x2 video and a 4x3 summary sheet (frames 1, 92, 184) for four episodes."""
    path.mkdir(parents=True, exist_ok=True)
    tw, th, bar = 320, 160, 22
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    n_frames = next(iter(truths.values())).shape[0]

    def resize_np(arr: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR))

    picks = [0, n_frames // 2 - 1, n_frames - 1]
    cell_h = 2 * (th + bar)
    sheet = Image.new("RGB", (tw * len(picks), cell_h * len(episode_ids)), "#121820")
    sdraw = ImageDraw.Draw(sheet)
    for r, ep_id in enumerate(episode_ids):
        for c, fi in enumerate(picks):
            x0, y0 = c * tw, r * cell_h
            sdraw.text((x0 + 6, y0 + 3), f"Ep {ep_id} Recording | {fi + 1}/{n_frames}", font=font, fill="white")
            sheet.paste(Image.fromarray(resize_np(truths[ep_id][fi])), (x0, y0 + bar))
            y1 = y0 + th + bar
            sdraw.text((x0 + 6, y1 + 3), f"Ep {ep_id} Pred (from f0) | {fi + 1}/{n_frames}", font=font, fill="#7dd3fc")
            sheet.paste(Image.fromarray(resize_np(preds[ep_id][fi])), (x0, y1 + bar))
    sheet.save(path / "comparison.png")

    video = []
    for fi in range(n_frames):
        canvas = Image.new("RGB", (tw * 2, cell_h * 2), "#121820")
        cdraw = ImageDraw.Draw(canvas)
        for idx, ep_id in enumerate(episode_ids[:4]):
            gx, gy = (idx % 2) * tw, (idx // 2) * cell_h
            cdraw.text((gx + 6, gy + 3), f"Ep {ep_id} Recording | {fi + 1}/{n_frames}", font=font, fill="white")
            canvas.paste(Image.fromarray(resize_np(truths[ep_id][fi])), (gx, gy + bar))
            y1 = gy + th + bar
            cdraw.text((gx + 6, y1 + 3), f"Ep {ep_id} Pred (from f0) | {fi + 1}/{n_frames}", font=font, fill="#7dd3fc")
            canvas.paste(Image.fromarray(resize_np(preds[ep_id][fi])), (gx, y1 + bar))
        video.append(np.asarray(canvas))
    if not _write_mp4(path / "comparison.mp4", np.stack(video), fps=fps):
        raise RuntimeError("ffmpeg failed")


def pick_grid_episodes(per_ep_metrics: list[dict]) -> list[int]:
    """Always include episode 0 and the worst active episode, plus two diverse others."""
    ids = [m["episode"] for m in per_ep_metrics]
    worst = min(per_ep_metrics, key=lambda m: m["rollout_vs_codec"])["episode"]
    chosen = [ids[0]]
    if worst not in chosen:
        chosen.append(worst)
    for cand in [12, ids[-1], ids[len(ids) // 2], ids[1], ids[2], ids[3]]:
        if cand in ids and cand not in chosen and len(chosen) < 4:
            chosen.append(cand)
    for cand in ids:
        if cand not in chosen and len(chosen) < 4:
            chosen.append(cand)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--warmup-lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--seconds", type=int, default=720)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--encode-all", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--p-start", type=float, default=0.0)
    args = p.parse_args()

    torch.manual_seed(42)
    ds = VidyaDataset(args.data)
    if not 1 <= args.episodes <= len(ds):
        p.error(f"--episodes must be in 1..{len(ds)}")
    episode_ids = list(range(args.episodes))
    encode_ids = list(range(len(ds))) if args.encode_all else episode_ids

    codec = ImageCodec.from_pretrained().cuda()
    t0 = time.monotonic()
    z, disc, cont = load_or_encode_full_episodes(ds, codec, args.cache, episode_ids, encode_ids=encode_ids)
    cache_seconds = time.monotonic() - t0
    print(f"Prepared {args.episodes} episodes in {cache_seconds:.1f}s: z={tuple(z.shape)}", flush=True)

    if args.resume is not None:
        model = VisualWorldModel.from_pretrained(args.resume).cuda()
        warmup_steps = 0
    else:
        model = VisualWorldModel.from_dataset(ds, codec).cuda()
        warmup_steps = args.warmup_steps
    trainable = sum(v.numel() for v in model.parameters() if v.requires_grad)
    fit_stats = fit_multi_episodes(
        model,
        z,
        disc,
        cont,
        args.out,
        warmup_steps=warmup_steps,
        warmup_lr=args.warmup_lr,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seconds=args.seconds,
        eval_every=args.eval_every,
        p_start=args.p_start,
    )
    del model
    torch.cuda.empty_cache()

    restored = VisualWorldModel.from_pretrained(args.out / "checkpoint").cuda().eval()
    generated = evaluate_all_latents(restored, z, disc, cont)

    per_ep_metrics = []
    truths: dict[int, np.ndarray] = {}
    refs: dict[int, np.ndarray] = {}
    preds_rgb: dict[int, np.ndarray] = {}

    for i, ep_id in enumerate(episode_ids):
        ep = ds.read_episode(ds.episode_index_by_id(ep_id), load_video=True)
        px = torch.from_numpy(ep.pixels[1:, 0]).permute(0, 3, 1, 2).cuda().float() / 255.0
        px = F.interpolate(px, size=restored.config.frame_hw, mode="bilinear", align_corners=False)[None]
        truth = frames(px)
        with torch.no_grad():
            ref = frames(restored.codec.decode(z[i : i + 1, 1:].float()))
            rgb = frames(restored.codec.decode(generated[i : i + 1].float()))
        per_frame_codec = [_psnr_uint8(a, b) for a, b in zip(rgb, ref, strict=True)]
        worst_idx = int(np.argmin(per_frame_codec))
        lat_err = (generated[i] - z[i, 1:].float()).square().mean((1, 2))
        per_ep_metrics.append(
            {
                "episode": ep_id,
                "seed": ep.seed,
                "split": ep.split,
                "active_controls": bool(ep.disc_action.any() or np.abs(ep.cont_action[:, 0, :2]).any()),
                "latent_mse": lat_err.mean().item(),
                "last_latent_mse": lat_err[-1].item(),
                "codec_vs_game": _psnr_uint8(ref, truth),
                "rollout_vs_game": _psnr_uint8(rgb, truth),
                "rollout_vs_codec": _psnr_uint8(rgb, ref),
                "worst_frame": worst_idx + 1,
                "worst_vs_codec": per_frame_codec[worst_idx],
                "last_vs_codec": per_frame_codec[-1],
            }
        )
        truths[ep_id], refs[ep_id], preds_rgb[ep_id] = truth, ref, rgb

    active_eps = [m for m in per_ep_metrics if m["active_controls"]]
    summary = {
        "n_episodes": args.episodes,
        "total_predicted_frames": args.episodes * disc.size(1),
        "trainable_parameters": trainable,
        "codec": codec.variant,
        "gpu": torch.cuda.get_device_name(),
        "cache_seconds": cache_seconds,
        **fit_stats,
        "mean_latent_mse": float(np.mean([m["latent_mse"] for m in per_ep_metrics])),
        "max_latent_mse": float(np.max([m["latent_mse"] for m in per_ep_metrics])),
        "mean_codec_vs_game": float(np.mean([m["codec_vs_game"] for m in per_ep_metrics])),
        "mean_rollout_vs_game": float(np.mean([m["rollout_vs_game"] for m in per_ep_metrics])),
        "min_rollout_vs_game": float(np.min([m["rollout_vs_game"] for m in per_ep_metrics])),
        "mean_rollout_vs_codec": float(np.mean([m["rollout_vs_codec"] for m in per_ep_metrics])),
        "min_rollout_vs_codec": float(np.min([m["rollout_vs_codec"] for m in per_ep_metrics])),
        "active_mean_rollout_vs_codec": float(np.mean([m["rollout_vs_codec"] for m in active_eps])),
        "active_min_rollout_vs_codec": float(np.min([m["rollout_vs_codec"] for m in active_eps])),
        "ep0": per_ep_metrics[0],
        "per_episode": per_ep_metrics,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2), flush=True)

    fps = int(ds.info["video_fps"])
    ep0_dir = args.out / "ep0"
    ep0_dir.mkdir(exist_ok=True)
    media(ep0_dir, truths[0], refs[0], preds_rgb[0], per_ep_metrics[0]["worst_frame"] - 1, fps)

    grid_ids = pick_grid_episodes(per_ep_metrics)
    save_grid_media(args.out / "grid", grid_ids, truths, preds_rgb, fps)


if __name__ == "__main__":
    main()
