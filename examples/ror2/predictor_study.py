"""Controlled follow-up to train_predictor.py on the same G2 recordings.

python -m examples.ror2.predictor_study --data dataset_g2 --baseline train_pred16_1212 \
    --out study --runs baseline one four control feedback
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.ror2.train_predictor import (
    CTX,
    HORIZON,
    fit,
    horizontal_motion,
    load_windows,
    rollout,
    save_comparison,
    targets,
    uint8,
)
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import VisualWorldModel, precompute_latents
from vidyagym.train.wm.trainer import _psnr_uint8


def transport_model(ds, codec):
    # Training frames: central crop phase correlation peaks two ticks after
    # the command. Median displacement scaled to 512x256, in pixels/degree.
    return VisualWorldModel.from_dataset(
        ds, codec, motion_px={"yaw": [-2.8, 0], "pitch": [0, 2.35]}, motion_lag=2
    )


def training_run(args, ds, cache, codec, name, path):
    """Use identical sampled prefixes for the two continuation schedules."""
    counts = {"one": 1, "four": 4, "control": 12, "feedback": 12, "transport": 12}
    resume = name in ("control", "feedback")
    horizons = (2, 4, 8) if name == "feedback" else (1,)
    steps = args.steps if resume else args.subset_steps
    torch.manual_seed(42)
    if resume:
        model = VisualWorldModel.from_pretrained(args.baseline / "split/checkpoint")
    elif name == "transport":
        model = transport_model(ds, codec)
        horizons = (1, 1, 2, 4, 8)
    else:
        model = VisualWorldModel.from_dataset(ds, codec)
    model.cuda()
    keys, batch = load_windows(
        ds,
        cache,
        "train",
        model.config.video_fps,
        episodes=range(counts[name]),
        horizon=8 if resume else max(horizons),
    )
    if resume:
        torch.manual_seed(123)
    metrics = fit(
        model,
        batch,
        len(keys),
        path,
        steps,
        args.seconds,
        False,
        horizons=horizons,
        lr=3e-5 if resume else 3e-4,
    )
    metrics.update(
        horizons=horizons, train_windows=len(keys), train_episodes=counts[name]
    )
    return metrics


@torch.no_grad()
def predict(model, batch, mode):
    """Decode in batches small enough for a single GPU."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "one_step":
            # Keep the real timing for the prefix, then use nominal timing in both branches.
            dt = batch["dt"].clone()
            dt[:, CTX - 1 :] = 1 / model.config.video_fps
            pred, _ = model(batch["z"][:, :-1], batch["disc"], batch["cont"], dt)
            pred = pred[:, CTX - 1 :]
        else:
            pred = rollout(model, batch, mode)
    error = (pred - batch["z"][:, CTX:].float()).square().mean((2, 3))
    return uint8(model.codec.decode(pred)), error.cpu().numpy()


def scores(rgb, errors, truth, motion):
    real = truth[:, 1:]
    moving = abs(motion) >= 8
    measured = horizontal_motion(np.concatenate([truth[:, :1], rgb], axis=1))
    result = dict(
        psnr=_psnr_uint8(rgb, real),
        first_psnr=_psnr_uint8(rgb[:, :1], real[:, :1]),
        last_psnr=_psnr_uint8(rgb[:, -1:], real[:, -1:]),
        latent_mse=errors.mean(axis=0).tolist(),
        moving=int(moving.sum()),
        direction=float((measured[moving] * motion[moving] > 0).mean())
        if moving.any()
        else None,
    )
    return result


def evaluate(model, keys, batch, truth, path):
    motion = horizontal_motion(truth)
    ids = np.array([k[0] for k in keys])
    first = {int(e): int(np.flatnonzero(ids == e)[0]) for e in np.unique(ids)}
    groups = {
        "all": np.arange(len(keys)),
        **{str(e): np.flatnonzero(ids == e) for e in first},
    }
    result = {
        name: dict(
            windows=len(ix),
            copy_psnr=_psnr_uint8(
                np.broadcast_to(truth[ix, :1], truth[ix, 1:].shape), truth[ix, 1:]
            ),
        )
        for name, ix in groups.items()
    }
    rows = {e: [("Game recording", truth[i, 1:])] for e, i in first.items()}
    for mode, label in [
        ("one_step", "One step | real history"),
        ("recorded", "16 steps | recorded controls"),
        ("idle", "16 steps | zero controls"),
        ("opposite_yaw", None),
        ("shuffled", None),
    ]:
        parts = [
            predict(model, batch(slice(i, i + 8)), mode) for i in range(0, len(keys), 8)
        ]
        rgb, errors = (np.concatenate(x) for x in zip(*parts, strict=True))
        for group, ix in groups.items():
            result[group][mode] = scores(rgb[ix], errors[ix], truth[ix], motion[ix])
        if label:
            for e, i in first.items():
                rows[e].append((label, rgb[i].copy()))
        del parts, rgb
    for e, i in first.items():
        dest = path / f"ep{e}"
        dest.mkdir()
        save_comparison(dest, rows[e], model.config.video_fps, keys[i][1])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument(
        "--runs",
        nargs="+",
        choices=[
            "baseline",
            "one",
            "four",
            "control",
            "feedback",
            "transport",
            "warp",
            "hard",
        ],
        required=True,
    )
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--subset-steps", type=int, default=1200)
    p.add_argument("--seconds", type=int, default=360)
    args = p.parse_args()
    if min(args.steps, args.subset_steps, args.seconds) < 1:
        p.error("Budgets must be positive")
    ds = VidyaDataset(args.data)
    baseline = args.baseline / "split/checkpoint"
    net = VisualWorldModel.from_pretrained(baseline).cuda().eval()
    codec, fps = net.codec, net.config.video_fps
    del net
    cache = precompute_latents(ds, codec, args.baseline.parent / "taesd_cache")
    keys, val = load_windows(ds, cache, "val", fps)
    truth = targets(ds, keys, codec.frame_hw)
    train_keys, train = load_windows(
        ds, cache, "train", fps, horizon=HORIZON, stride=HORIZON
    )
    for name in args.runs:
        path = args.out / name
        path.mkdir(parents=True, exist_ok=False)
        metrics = {"run": name, "val_keys": keys}
        checkpoint = baseline
        if name == "hard":
            checkpoint = args.out / "transport/checkpoint"
        elif name not in ("baseline", "warp"):
            metrics.update(training_run(args, ds, cache, codec, name, path))
            checkpoint = path / "checkpoint"
        if name == "warp":
            # No learned change: move every cell, including the interface.
            model = transport_model(ds, codec).cuda().eval()
            with torch.no_grad():
                head = model.readout[-1]
                head.weight.zero_()
                head.bias.zero_()
                head.bias[codec.latent_channels :] = 50
        else:
            model = VisualWorldModel.from_pretrained(checkpoint).cuda().eval()
            if name == "hard":
                model.config.hard_transport = True
        n = metrics.get("train_episodes", 12)
        train_ids = [i for i, (ep, _) in enumerate(train_keys) if ep < n]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            errors = []
            for i in range(0, len(train_ids), 12):
                samples = train(train_ids[i : i + 12])
                diff = rollout(model, samples) - samples["z"][:, CTX:].float()
                errors.append(diff.square().mean((1, 2, 3)))
            mse = torch.cat(errors)
            metrics["train_rollout_mse"] = mse.mean().item()
            metrics["episode0_mse"] = (
                mse[[train_keys[i][0] == 0 for i in train_ids]].mean().item()
            )
        metrics["val"] = evaluate(model, keys, val, truth, path)
        (path / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False)
        )
        print(
            name,
            "train",
            metrics["train_rollout_mse"],
            "val PSNR by episode",
            {k: round(v["recorded"]["psnr"], 3) for k, v in metrics["val"].items()},
            flush=True,
        )
        del model


if __name__ == "__main__":
    main()
