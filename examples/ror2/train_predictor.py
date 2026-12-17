"""Single-GPU RoR2 G2 experiment. No live game, state inputs or Waypoint weights.

python examples/ror2/train_predictor.py --data dataset_g2 --out train_predictor_run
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

from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.data.windows import episode_dt
from vidyagym.train.wm import ImageCodec, VisualWorldModel, precompute_latents
from vidyagym.train.wm.trainer import _psnr_uint8

CTX, HORIZON = 16, 16
START = 25  # Observations 25..40 -> 41..56, actions 40..55.


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def load_windows(
    ds,
    cache,
    split,
    fps,
    *,
    single=False,
    device="cuda",
    episodes=None,
    horizon=1,
    stride=None,
):
    """Index compact contiguous valid windows, not materialized copies of every clip."""
    length = CTX + (HORIZON if single or split == "val" else horizon)
    if stride is None:
        stride = HORIZON if split == "val" else 1
    arrays = {k: [] for k in ("z", "disc", "cont", "dt")}
    indices, keys = [], []
    base = 0
    for idx, meta in enumerate(ds.episodes):
        if meta["split"] != split or (single and int(meta["episode_idx"]) != 0):
            continue
        if episodes is not None and int(meta["episode_idx"]) not in episodes:
            continue
        ep = ds.read_episode(idx)
        if (
            ep.schema_version < 2
            or len(ep.agent_ids) != 1
            or ep.n_obs != ep.n_transitions + 1
        ):
            raise ValueError(
                "Expected single-player v2 episodes with a final observation"
            )
        with np.load(cache / f"ep_{ep.episode_idx:06d}.npz") as arc:
            z = arc["latents"][:, 0]
        if len(z) != ep.n_transitions:
            raise ValueError("Video and transition lengths disagree")
        # The shared latent cache starts at obs[1], not the reset observation.
        arrays["z"].append(z)
        arrays["disc"].append(ep.disc_action[:, 0])
        arrays["cont"].append(ep.cont_action[:, 0])
        arrays["dt"].append(episode_dt(ep, fps))
        starts = [START] if single else range(1, ep.n_obs - length + 1, stride)
        for start in starts:
            end = start + length - 1
            if (
                end >= ep.n_obs
                or not ep.valid[start:end].all()
                or ep.done[start : end - 1].any()
            ):
                continue
            indices.append(base + start - 1)
            keys.append((ep.episode_idx, start))
        base += len(z)
    if not indices:
        raise ValueError(f"No usable {split} windows")
    data = {
        k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in arrays.items()
    }
    offsets = torch.tensor(indices, device=device)[:, None] + torch.arange(
        length, device=device
    )

    def batch(rows):
        ix = offsets[rows]
        # z[ix] is obs[ix+1]; action[ix+1] predicts the following frame.
        return {k: x[ix if k == "z" else ix[:, 1:]] for k, x in data.items()}

    return keys, batch


def targets(ds, keys, hw):
    result = []
    last_id = None
    for ep_id, start in keys:
        if ep_id != last_id:
            ep = ds.read_episode(ds.episode_index_by_id(ep_id), load_video=True)
            last_id = ep_id
        i = start + CTX - 1
        x = (
            torch.from_numpy(ep.pixels[i : i + HORIZON + 1, 0])
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        result.append(F.interpolate(x, hw, mode="bilinear", align_corners=False))
    return uint8(torch.stack(result))


def uint8(rgb):
    return (rgb.permute(0, 1, 3, 4, 2) * 255).round().byte().cpu().numpy()


def alignment(ds):
    """G2-only diagnostic: look follows 20 scalars in the sorted, flattened state."""
    pairs = [[] for _ in range(5)]
    for ep in ds.iter_episodes():
        if ep.split != "train":
            continue
        look = ep.state[:, 0, 20:23]
        if not np.allclose(np.linalg.norm(look, axis=-1), 1, atol=0.02):
            return None  # Different plugin schema; never infer a camera from unrelated fields.
        yaw = np.degrees(np.unwrap(np.arctan2(look[:, 0], look[:, 2])))
        cmd = ep.cont_action[:, 0, ds.info["cont_names"].index("yaw")]
        for lag, rows in enumerate(pairs):
            rows.append(np.stack([cmd[: len(cmd) - lag], np.diff(yaw)[lag:]], axis=1))
    return [
        round(float(np.corrcoef(np.concatenate(rows).T)[0, 1]), 4) for rows in pairs
    ]


def prefill(model, batch):
    return model.init_memory(
        batch["z"][:, :CTX],
        is_latent=True,
        prefix_disc=batch["disc"][:, : CTX - 1],
        prefix_cont=batch["cont"][:, : CTX - 1],
        prefix_dt=batch["dt"][:, : CTX - 1],
    )


@torch.no_grad()
def rollout(model, batch, mode="recorded", decode=False):
    memory = prefill(model, batch)
    disc = batch["disc"][:, CTX - 1 :].clone()
    cont = batch["cont"][:, CTX - 1 :].clone()
    if mode == "idle":
        disc.zero_()
        cont.zero_()
    elif mode == "shuffled":
        order = torch.randperm(HORIZON, generator=torch.Generator().manual_seed(103))
        disc, cont = disc[:, order], cont[:, order]
    elif mode == "opposite_yaw":
        cont[..., model.config.cont_names.index("yaw")].neg_()
    preds = []
    for i in range(HORIZON):
        # Use the nominal duration, never the recording's future frame timings.
        out, memory = model.step(memory, disc[:, i], cont[:, i], decode=decode)
        preds.append(out.z_next)
    return torch.cat(preds, dim=1)


def horizontal_motion(frames):
    """Coarse visual motion proxy: match a central background strip at 4 px resolution."""
    x = torch.from_numpy(frames).cuda().float().mean(-1)
    x = F.avg_pool2d(x, 4)
    left = x[:, :-1, 10:31, 20:-20]
    errors = torch.stack(
        [
            (left - x[:, 1:, 10:31, 20 + j : x.size(-1) - 20 + j]).abs().mean((-1, -2))
            for j in range(-16, 17)
        ],
        dim=-1,
    )
    return ((errors.argmin(-1) - 16) * 4).cpu().numpy()


def save_comparison(path, labeled_rows, fps, start):
    """Label each row and source observation in both the strip and video."""
    h, w = labeled_rows[0][1].shape[1:3]
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    strips = []
    for i in range(HORIZON):
        im = Image.new("RGB", (w, (h + 26) * len(labeled_rows)), "#131922")
        draw = ImageDraw.Draw(im)
        for r, (label, frames) in enumerate(labeled_rows):
            top = r * (h + 26)
            draw.text(
                (8, top + 3),
                f"{label}   |   obs {start + CTX + i}",
                font=font,
                fill="white",
            )
            im.paste(Image.fromarray(frames[i]), (0, top + 26))
        strips.append(np.asarray(im))
    Image.fromarray(np.hstack([strips[i] for i in (0, 5, 10, 15)])).save(
        path / "comparison.png"
    )
    if not _write_mp4(path / "comparison.mp4", np.stack(strips), fps=round(fps)):
        raise RuntimeError("ffmpeg failed")


def fit(model, batch, count, path, steps, seconds, single, *, horizons=(1,), lr=3e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), fused=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    model.codec.eval()
    best, best_step = math.inf, 0
    t0 = clock()
    with (path / "curve.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            frac = max(step / steps, (time.monotonic() - t0) / seconds)
            opt.param_groups[0]["lr"] = (
                lr
                * min(step / 30, 1)
                * (0.05 + 0.95 * math.cos(min(frac, 1) * math.pi / 2) ** 2)
            )
            data = (
                batch(slice(None))
                if single
                else batch(torch.randint(count, (4,), device="cuda"))
            )
            horizon = horizons[(step - 1) * len(horizons) // steps]
            if not single:
                data = {k: v[:, : CTX + horizon - (k != "z")] for k, v in data.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, stats = model.training_step(
                    data, input_noise=0.04, rollout_steps=horizon
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if step in (1, 25, steps) or step % 100 == 0 or frac >= 1:
                row = {
                    "step": step,
                    "horizon": horizon,
                    "loss": loss.item(),
                    "train_mse": stats["mse"].item(),
                    "seconds": clock() - t0,
                }
                if "rollout_mse" in stats:
                    row["rollout_mse"] = stats["rollout_mse"].item()
                if single:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        score = F.mse_loss(
                            rollout(model, data), data["z"][:, CTX:].float()
                        ).item()
                    row["open_loop_mse"] = score
                    if score < best:
                        best, best_step = score, step
                        model.save_pretrained(path / "checkpoint")
                print(json.dumps(row), file=log, flush=True)
                print(path.name, row, flush=True)
            if frac >= 1:
                break
    if not single:
        model.save_pretrained(path / "checkpoint")
        best_step = step
    return dict(
        steps=step,
        selected_step=best_step,
        fit_seconds=clock() - t0,
        peak_training_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


@torch.no_grad()
def drift_diagnostic(model, batch, generated):
    """Compare the same targets with real vs. generated visual histories."""
    z = batch["z"].float()
    dt = torch.full_like(batch["dt"], 1 / model.config.video_fps)
    teacher_forced, _ = model(z[:, :-1], batch["disc"], batch["cont"], dt)
    result = {}
    for name, x in (
        ("real_history", teacher_forced[:, CTX - 1 :]),
        ("generated_history", generated),
        ("previous_real_frame", z[:, CTX - 1 : -1]),
    ):
        mse = (x - z[:, CTX:]).square().mean((0, 2, 3))
        result[name] = {str(i): mse[i - 1].item() for i in (1, 4, 8, 16)}
    return result


@torch.no_grad()
def evaluate(model, batch, real, path, start):
    gt = real[:, 1:]
    motion = horizontal_motion(real)
    moving = np.abs(motion) >= 8
    z = batch["z"][:, CTX:].float()
    ref = uint8(model.codec.decode(z))
    stats = dict(
        windows=len(gt),
        codec_psnr=_psnr_uint8(ref, gt),
        persistence_psnr=_psnr_uint8(np.broadcast_to(real[:, :1], gt.shape), gt),
        moving_transitions=int(moving.sum()),
    )
    rows = [("Recording", gt[0]), ("Frozen image codec", ref[0])]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for mode in ("recorded", "idle", "shuffled", "opposite_yaw"):
            pred = rollout(model, batch, mode)
            if mode == "recorded":
                stats["latent_mse_at_step"] = drift_diagnostic(model, batch, pred)
            rgb = uint8(model.codec.decode(pred))
            shift = horizontal_motion(np.concatenate([real[:, :1], rgb], axis=1))
            # Only the recorded controls have a known ground truth. Other
            # scores measure sensitivity relative to that SAME continuation.
            stats[mode] = dict(
                latent_mse=F.mse_loss(pred, z).item(),
                psnr=_psnr_uint8(rgb, gt),
                vs_codec_psnr=_psnr_uint8(rgb, ref),
                psnr_by_horizon={
                    str(i): _psnr_uint8(rgb[:, :i], gt[:, :i]) for i in (1, 4, 8, 16)
                },
                motion_mae_px=float(np.abs(shift - motion).mean()),
                direction_accuracy=float((shift[moving] * motion[moving] > 0).mean())
                if moving.any()
                else None,
            )
            if mode in ("recorded", "idle"):
                rows.append((f"Predictor: {mode} actions", rgb[0]))
    save_comparison(path, rows, model.config.video_fps, start)
    return stats


@torch.no_grad()
def benchmark(model, batch):
    rates = {}
    for decode in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mem = prefill(model, batch)
            for i in range(120):
                if i == 20:
                    t0 = clock()
                j = CTX - 1 + i % HORIZON
                _, mem = model.step(
                    mem, batch["disc"][:, j], batch["cont"][:, j], decode=decode
                )
            rates["rgb_fps" if decode else "latent_fps"] = 100 / (clock() - t0)
    return rates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["clip", "split", "both"], default="both")
    p.add_argument("--clip-steps", type=int, default=1500)
    p.add_argument("--split-steps", type=int, default=3000)
    p.add_argument("--seconds", type=int, default=480, help="Time cap per fit")
    args = p.parse_args()
    if min(args.clip_steps, args.split_steps, args.seconds) < 1:
        p.error("Steps and budgets must be positive")
    ds = VidyaDataset(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    codec = ImageCodec.from_pretrained().cuda()
    fps = ds.info.get("measured_fps") or ds.info["video_fps"]
    t0 = clock()
    cache = precompute_latents(ds, codec, args.out.parent / "taesd_cache")
    summary = dict(
        cache_seconds=clock() - t0,
        codec=codec.variant,
        fps=fps,
        gpu=torch.cuda.get_device_name(),
        yaw_correlation_lags_0_to_4=alignment(ds),
    )
    print(summary, flush=True)
    for mode in ["clip", "split"] if args.mode == "both" else [args.mode]:
        torch.manual_seed(42)
        path = args.out / mode
        path.mkdir()
        single = mode == "clip"
        keys, batch = load_windows(ds, cache, "train", fps, single=single)
        model = VisualWorldModel.from_dataset(ds, codec).cuda()
        summary["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        metrics = fit(
            model,
            batch,
            len(keys),
            path,
            args.clip_steps if single else args.split_steps,
            args.seconds,
            single,
        )
        del model
        net = VisualWorldModel.from_pretrained(path / "checkpoint").cuda().eval()
        if not single:
            keys, batch = load_windows(ds, cache, "val", fps)
        metrics["eval_windows"] = keys
        metrics.update(benchmark(net, batch(slice(0, 1))))
        metrics.update(
            evaluate(
                net,
                batch(slice(None)),
                targets(ds, keys, codec.frame_hw),
                path,
                keys[0][1],
            )
        )
        summary[mode] = metrics
        (args.out / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False)
        )
        print(json.dumps(metrics), flush=True)
        del net, batch


if __name__ == "__main__":
    main()
