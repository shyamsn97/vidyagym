"""Reload an RGB-only joint checkpoint and score independent 16-step RoR2 clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import default_collate

from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import JointWorldModel, precompute_latents
from vidyagym.train.wm.pipeline import evaluate_joint


def comparison(path, ds, model, keys, batch, prediction, baseline=None):
    """One start per held-out episode, no selection by prediction quality."""
    first = {}
    for i, (ep, _) in enumerate(keys):
        first.setdefault(ep, i)
    frames = []
    hw = tuple(model.config.frame_hw)
    font = ImageFont.load_default()
    labels = ["Recorded", "Frozen codec", "Joint prediction"]
    if baseline is not None:
        labels[2:] = [baseline[0], f"Joint {parameter_label(model)}"]
    for ep, i in first.items():
        start = keys[i][1]
        row = ds.read_episode(ds.episode_index_by_id(ep), load_video=True, target_hw=hw)
        z = batch["z"][i, :, 0].float()
        rows = [z]
        if baseline is not None:
            rows.append(torch.cat((z[:1], baseline[1][i, :, 0])))
        rows.append(torch.cat((z[:1], prediction[i, :, 0])))
        decoded = model.codec.decode(torch.stack(rows))
        decoded = (decoded.permute(0, 1, 3, 4, 2) * 255).round().byte().numpy()
        for j in range(len(z)):
            rgb = np.concatenate((row.pixels[start + j, 0], *decoded[:, j]), axis=1)
            canvas = Image.new("RGB", (len(labels) * hw[1], hw[0] + 38), (18, 19, 23))
            canvas.paste(Image.fromarray(rgb), (0, 20))
            draw = ImageDraw.Draw(canvas)
            for k, label in enumerate(labels):
                draw.text((k * hw[1] + 6, 4), label, font=font, fill="white")
            text = f"Episode {ep}   |   seed frame {start}   |   step {j}/{len(z) - 1}"
            draw.text((6, hw[0] + 23), text, font=font, fill="white")
            frames.append(
                np.asarray(canvas.resize((canvas.width * 2, canvas.height * 2)))
            )
    video = _write_mp4(path / "held_out.mp4", np.stack(frames), fps=8)
    if video is None:
        raise RuntimeError("ffmpeg failed to create held_out.mp4")


def parameter_label(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--compare-run",
        type=Path,
        help="Include a previous joint checkpoint on the same rollout seeds.",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    ds = VidyaDataset(args.data)
    model = JointWorldModel.from_pretrained(args.run / "checkpoint").eval()
    c = model.config
    if (
        c.state_dim
        or c.entity_dim
        or c.view_owners != [0]
        or c.n_agents != 1
        or not c.predict_outcomes
    ):
        raise ValueError("Expected a single-player RoR2 RGB checkpoint with outcomes")
    shards = precompute_latents(
        ds, model.codec, args.cache, device="cpu", include_reset=True
    )
    train, val = model.windows(ds, cache=shards, length=16)
    if val.split_digest != c.split_digest:
        raise ValueError("Splits differ from checkpoint")
    mean_reward = torch.cat(
        [e["reward"][e["reward_known"]] for e in train.episodes.values()]
    ).mean()
    indices = [
        i
        for i, (_, start) in enumerate(val.rows)
        if start % 16 == 0 and val[i]["valid"].all()
    ]
    keys = [val.rows[i] for i in indices]
    batch = default_collate([val[i] for i in indices])
    if "state" in batch or not batch["eligible"].all():
        raise ValueError("Requires uninterrupted RGB-only action replay")
    # Reproduce the original validation on exactly the same windows after loading.
    fit = json.loads((args.run / "metrics.json").read_text())
    first = default_collate(
        [val[val.rows.index(tuple(key))] for key in fit["eval_windows"]]
    )
    reloaded, _ = evaluate_joint(model, first)
    for k, v in fit["validation"].items():
        if not np.isclose(reloaded[k], v, atol=1e-5, rtol=1e-5):
            raise RuntimeError(f"Reload mismatch for {k}: {reloaded[k]} vs {v}")
    metrics, pred = evaluate_joint(model, batch, train_reward_mean=mean_reward)
    report = dict(
        reload_parity=True,
        split_digest=c.split_digest,
        clock=c.clock_source,
        train_mean_reward=mean_reward.item(),
        clips=len(keys),
        steps_per_clip=16,
        recorded=metrics,
        mean_seconds_at_horizon={
            str(h): float(batch["dt"][:, :h].sum(1).mean()) for h in (1, 4, 8, 16)
        },
        note="Idle and shifted predictions are scored against the original future, not matched interventions.",
    )
    baseline = None
    if args.compare_run:
        other = JointWorldModel.from_pretrained(args.compare_run / "checkpoint").eval()
        for key in (
            "split_digest",
            "video_fps",
            "frame_hw",
            "agent_ids",
            "view_owners",
            "disc_names",
            "disc_heads",
            "cont_names",
            "state_dim",
            "entity_dim",
            "codec_id",
        ):
            if getattr(other.config, key) != getattr(c, key):
                raise ValueError(f"Cannot compare models with different {key}")
        stats, previous = evaluate_joint(other, batch, train_reward_mean=mean_reward)
        baseline = (f"Joint {parameter_label(other)}", previous)
        report["baseline"] = {"name": baseline[0], "recorded": stats}
        truth = batch["z"][:, 1:].float()
        report["clips_beating_baseline"] = int(
            (
                (pred - truth).square().flatten(1).mean(1)
                < (previous - truth).square().flatten(1).mean(1)
            ).sum()
        )
    for name, changes in (
        ("fixed_8hz", dict(dt=torch.full_like(batch["dt"], 1 / 8))),
        (
            "idle",
            dict(
                disc=torch.zeros_like(batch["disc"]),
                cont=torch.zeros_like(batch["cont"]),
            ),
        ),
        (
            "time_shift_4",
            dict(disc=batch["disc"].roll(4, 1), cont=batch["cont"].roll(4, 1)),
        ),
    ):
        stats, alt = evaluate_joint(
            model, {**batch, **changes}, train_reward_mean=mean_reward
        )
        stats["change_from_recorded_prediction_mse"] = (
            (alt - pred).square().mean().item()
        )
        report[name] = stats
    truth = batch["z"][:, 1:].float()
    errors = (pred - truth).square().mean((2, 3, 4))
    repeat_errors = (batch["z"][:, :1].float() - truth).square().mean((2, 3, 4))
    report["clips_beating_persistence"] = int((errors.mean(1) < repeat_errors.mean(1)).sum())
    report["controls"] = dict(disc=c.disc_names, cont=c.cont_names)
    report["per_clip"] = [
        dict(
            episode=ep,
            start=start,
            mse=errors[i].tolist(),
            repeat_mse=repeat_errors[i].tolist(),
            dt=batch["dt"][i].tolist(),
            disc=batch["disc"][i, :, 0].tolist(),
            cont=batch["cont"][i, :, 0].tolist(),
        )
        for i, (ep, start) in enumerate(keys)
    ]
    (args.run / "held_out.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("per_clip", "controls")},
            indent=2,
        )
    )
    comparison(args.run, ds, model, keys, batch, pred, baseline)


if __name__ == "__main__":
    main()
