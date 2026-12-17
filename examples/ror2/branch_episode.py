"""Run with python -m examples.ror2.branch_episode {probe,collect,fit} --help.

Probe changes controls for the memorized G2 clip. Collect runs the native
game twice; fit gives both timelines a single canonical prefix and no path ID.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from examples.ror2.overfit_episode import fit_sequences, frames, simulate
from vidyagym.cli.wm import _write_mp4
from vidyagym.data import VidyaDataset
from vidyagym.train.wm import VisualWorldModel
from vidyagym.train.wm.trainer import _psnr_uint8 as psnr

FORK = 40
END = FORK + 32
FPS = 8


def save_results(path, metrics, rows, picks):
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics, flush=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    n, h, w, _ = rows[0][1].shape
    video = []
    for i in range(n):
        frame = Image.new("RGB", (w * 2, (h + 26) * 2), "#131922")
        for j, (name, row) in enumerate(rows):
            x, y = j % 2 * w, j // 2 * (h + 26)
            ImageDraw.Draw(frame).text(
                (x + 6, y + 2), f"{name} | frame {i + 1}", font=font, fill="white"
            )
            frame.paste(Image.fromarray(row[i]), (x, y + 26))
        video.append(np.asarray(frame))
    Image.fromarray(np.vstack([video[t - 1] for t in picks])).save(
        path / "comparison.png"
    )
    if not _write_mp4(path / "comparison.mp4", np.stack(video), fps=FPS):
        raise RuntimeError("Video encoding failed")


def controls(disc, cont, names):
    """Preserve neutral cursor coordinates and randomize complete valid actions."""
    d = disc.repeat(4, 1, 1)
    c = cont.repeat(4, 1, 1)
    d[1].zero_()
    c[1].zero_()
    for key in ("cursor_x", "cursor_y"):
        if key in names:
            c[1, :, names.index(key)] = 0.5
    for key in ("yaw", "pitch"):
        c[2, :, names.index(key)].neg_()
    order = torch.randperm(disc.size(1), generator=torch.Generator().manual_seed(42))
    d[3], c[3] = disc[0, order], cont[0, order]
    return d, c


@torch.no_grad()
def replay(model, first, disc, cont):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = simulate(model, first, disc, cont)
    return np.stack([frames(model.codec.decode(row[None])) for row in pred])


def resize(rgb, model):
    x = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, model.config.frame_hw, mode="bilinear", align_corners=False)


def probe(args):
    ds = VidyaDataset(args.data)
    ep = ds.read_episode(ds.episode_index_by_id(0), load_video=True)
    model = VisualWorldModel.from_pretrained(args.checkpoint).cuda().eval()
    if ep.n_obs != ep.n_transitions + 1 or not ep.valid.all() or ep.done[:-1].any():
        raise ValueError("Expected one contiguous v2 episode")
    if (
        list(ds.info["disc_names"]) != model.config.disc_names
        or list(ds.info["cont_names"]) != model.config.cont_names
    ):
        raise ValueError("Action layout mismatch")
    disc, cont = controls(
        torch.tensor(ep.disc_action[:, 0])[None],
        torch.tensor(ep.cont_action[:, 0])[None],
        model.config.cont_names,
    )
    x = resize(ep.pixels[:, 0], model)
    z0 = model.codec.encode(x[None, :1])
    rgb = replay(model, z0.expand(4, -1, -1, -1), disc.cuda(), cont.cuda())
    labels = ["Recorded inputs", "Idle", "Reverse yaw and pitch", "Shuffled inputs"]
    results = dict(
        frames=ep.n_transitions, recorded_vs_game=psnr(rgb[0], frames(x[None, 1:]))
    )
    for label, row in zip(labels[1:], rgb[1:], strict=True):
        diff = np.abs(row.astype(np.int16) - rgb[0]).mean((1, 2, 3))
        results[label] = dict(
            vs_recorded_prediction_db=psnr(row, rgb[0]),
            pixel_mae=float(diff.mean()),
            first_mae_over_5=next((i + 1 for i, d in enumerate(diff) if d > 5), None),
        )
    args.out.mkdir(parents=True, exist_ok=False)
    save_results(
        args.out, results, list(zip(labels, rgb, strict=True)), [16, ep.n_transitions]
    )


def command(t, side):
    # Shared sweep returns to the original view; settle before the fork.
    if t < FORK:
        return 0, 3.0 if t < 10 else -3.0 if t < 20 else 0.0
    return 1, side * 9.0 if t < FORK + 8 else 0.0


def match(position, look, pixels):
    yaw = np.degrees(np.unwrap(np.arctan2(look[..., 0], look[..., 2]), axis=1))
    turn = yaw[:, -1] - yaw[:, FORK]
    gap = np.linalg.norm(position[0, FORK] - position[1, FORK])
    angle = np.degrees(np.arccos(np.clip(np.dot(*look[:, FORK]), -1, 1)))
    distance = np.linalg.norm(position[:, -1] - position[:, FORK], axis=1)
    similarity = psnr(*pixels[:, FORK])
    return dict(
        position_gap=float(gap),
        look_gap_deg=float(angle),
        fork_image_db=similarity,
        turns_deg=turn.tolist(),
        distance=distance.tolist(),
        matched=bool(
            gap < 0.5
            and angle < 2
            and similarity > 22
            and turn[0] < -40
            and turn[1] > 40
            and distance.min() > 1
        ),
    )


def collect(args):
    import vidyagym

    args.out.mkdir(parents=True, exist_ok=False)
    env = vidyagym.make("ror2/stage")
    recordings = []
    try:
        for side in (-1, 1):
            obs, info = env.reset(
                seed=args.seed, options={"scene": args.scene, "difficulty": "Drizzle"}
            )
            print("reset", side, info["reset"]["scene"], flush=True)
            if info["reset"]["scene"] != args.scene:
                raise ValueError("Unexpected stage")
            data = {k: [] for k in ("pixels", "position", "look", "w", "yaw")}
            for t in range(END + 1):
                agent = obs["agent_0"]
                data["pixels"].append(agent["pixels"].copy())
                for key in ("position", "look"):
                    data[key].append(agent["state"][key].copy())
                if t == END:
                    break
                w, yaw = command(t, side)
                data["w"].append(w)
                data["yaw"].append(yaw)
                action = {**env.noop_action["agent_0"], "w": w, "yaw": np.float32(yaw)}
                obs, _, term, trunc, _ = env.step({"agent_0": action})
                if term["__all__"] or trunc["__all__"]:
                    raise RuntimeError("Episode ended before the fork completed")
            recordings.append(data)
    finally:
        env.close()
    arrays = {k: np.stack([r[k] for r in recordings]) for k in recordings[0]}
    stats = match(arrays["position"], arrays["look"], arrays["pixels"])
    stats.update(seed=args.seed, scene=args.scene, fork=FORK)
    print(stats, flush=True)
    np.savez_compressed(args.out / "pair.npz", **arrays)
    (args.out / "match.json").write_text(json.dumps(stats, indent=2))
    if not stats["matched"]:
        raise RuntimeError(
            "Seeded resets or actual paths did not meet the match criteria"
        )


def fit(args):
    torch.manual_seed(42)
    with np.load(args.pair) as pair:
        stats = match(pair["position"], pair["look"], pair["pixels"])
        if not stats["matched"]:
            raise ValueError("Unmatched fork")
        expected = np.array(
            [[command(t, side) for t in range(END)] for side in (-1, 1)]
        )
        if not np.array_equal(np.stack([pair["w"], pair["yaw"]], -1), expected):
            raise ValueError(
                "Expected identical inputs except for eight opposite yaw commands"
            )
        model = VisualWorldModel.from_pretrained(args.checkpoint).cuda().eval()
        cfg = model.config
        pixels = torch.stack([resize(row, model) for row in pair["pixels"]])
        disc = torch.zeros(2, END, len(cfg.disc_names), device="cuda", dtype=torch.long)
        cont = torch.zeros(2, END, len(cfg.cont_names), device="cuda")
        disc[:, :, cfg.disc_names.index("w")] = torch.as_tensor(
            pair["w"], device="cuda"
        )
        cont[:, :, cfg.cont_names.index("yaw")] = torch.as_tensor(
            pair["yaw"], device="cuda"
        )
        for k in ("cursor_x", "cursor_y"):
            if k in cfg.cont_names:
                cont[:, :, cfg.cont_names.index(k)] = 0.5
    truth = np.stack([frames(row[None, 1:]) for row in pixels])
    z = model.codec.encode(pixels)
    ref = np.stack([frames(model.codec.decode(row[None, 1:])) for row in z])
    # Two seeded game runs have minor animation/timing differences. Make
    # the model inputs identical so not even a HUD pixel can reveal the path.
    z[1, : FORK + 1] = z[0, : FORK + 1].clone()
    stats.update(fit_sequences(args, model, z, disc, cont))
    del model
    net = VisualWorldModel.from_pretrained(args.out / "checkpoint").cuda().eval()
    # Run separately in reverse order. Same first image, no branch index.
    rgb = np.stack(
        [replay(net, z[:1, :1], disc[i : i + 1], cont[i : i + 1])[0] for i in (1, 0)]
    )[::-1]
    if not np.array_equal(rgb[0, :FORK], rgb[1, :FORK]):
        raise RuntimeError("Prediction diverged before the controls changed")
    stats["identical_prefix"] = FORK
    stats["real_paths_db"] = psnr(*truth[:, FORK:])
    for i, key in enumerate(("left", "right")):
        future = rgb[i, FORK:]
        target = ref[i, FORK:]
        stats[key] = dict(
            vs_game=psnr(future, truth[i, FORK:]),
            vs_wrong_game=psnr(future, truth[1 - i, FORK:]),
            codec_vs_game=psnr(target, truth[i, FORK:]),
            vs_codec=psnr(future, target),
            last_vs_codec=psnr(future[-1], target[-1]),
            worst_vs_codec=min(psnr(x, y) for x, y in zip(future, target, strict=True)),
        )
    save_results(
        args.out,
        stats,
        [
            ("Game: left", truth[0]),
            ("Game: right", truth[1]),
            ("Model: left", rgb[0]),
            ("Model: right", rgb[1]),
        ],
        [FORK, FORK + 12, END],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for fn in (probe, collect, fit):
        p = commands.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        p.add_argument("--out", type=Path, required=True)
        if fn != collect:
            p.add_argument("--checkpoint", type=Path, required=True)
        if fn == probe:
            p.add_argument("--data", type=Path, required=True)
        elif fn == collect:
            p.add_argument("--seed", type=int, default=11)
            p.add_argument("--scene", default="golemplains2")
        else:
            p.add_argument("--pair", type=Path, required=True)
            p.add_argument("--steps", type=int, default=2400)
            p.add_argument("--seconds", type=int, default=850)
            p.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    args.fn(args)
