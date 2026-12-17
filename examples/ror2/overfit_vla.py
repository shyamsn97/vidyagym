"""Offline RoR2 memorization test. See docs/VIDYAVLA_IMPLEMENTATION.md."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from vidyagym.gym.input_space import STANDARD_ACTION_SPACE, STANDARD_NOOP_ACTION
from vidyagym.train.vla.actions import ActionSpec
from vidyagym.train.vla.cache import extract
from vidyagym.train.vla.data import read_clip
from vidyagym.train.vla.fit import fit, restore
from vidyagym.train.vla.metrics import baselines, passes, score, summary
from vidyagym.train.vla.policy import PixelPolicy
from vidyagym.train.vla.smolvlm import FrozenSmolVLM

DATA = Path("examples/ror2/train_drift_1212/dataset_g2/dataset_g2")
TASK = "Play Risk of Rain 2. Choose the next controls."
SPEC = ActionSpec(
    ("w", "a", "s", "d", "space", "shift", "ctrl", "r", "e", "q", "mouse_left", "mouse_right"),
    ("yaw", "pitch"),
    (14.0, 8.25),
)


def load(path, episode):
    return read_clip(path, episode, SPEC, env_id="ror2/stage", hz=8)


def audit(clip):
    print(json.dumps(clip.identity(), indent=2))
    for start in (120, 0):
        held, angles = clip.held[start:], clip.degrees[start:]
        if not len(held):
            continue
        print(f"[{start},{len(clip.rgb)}): {len(np.unique(held, axis=0))} chords")
        print("Support:", dict(zip(SPEC.buttons, held.sum(0).astype(int).tolist())))
        print("Degrees:", angles.min(0), "to", angles.max(0))
        for key, value in baselines(SPEC, held, angles).items():
            print(key, summary(value))


def annotate(path, rgb, start, target, pred):
    from vidyagym.cli.wm import _write_mp4

    font = ImageFont.load_default(size=15)
    frames = []
    for i, frame in enumerate(rgb):
        img = Image.new("RGB", (frame.shape[1], frame.shape[0] + 82), "#112032")
        img.paste(Image.fromarray(frame))
        draw = ImageDraw.Draw(img)
        draw.text(
            (12, frame.shape[0] + 5),
            f"G2  /  {start + i:03}    Recorded RGB replay     |     yaw, pitch (deg)",
            fill="#92b6dc",
            font=font,
        )
        for j, (label, (buttons, look)) in enumerate([("Teacher", target), ("Adapter", pred)]):
            keys = " + ".join(k for k, b in zip(SPEC.buttons, buttons[i]) if b) or "-"
            y = frame.shape[0] + 30 + j * 23
            color = (
                "#ffffff" if not j else ("#7ce6be" if np.array_equal(buttons[i], target[0][i]) else "#ff9574")
            )
            draw.text((12, y), f"{label}     {look[i, 0]:+.2f}, {look[i, 1]:+.2f}", font=font, fill=color)
            draw.text((215, y), keys, font=font, fill=color)
        frames.append(np.asarray(img))
    if not _write_mp4(path, np.stack(frames), fps=8):
        raise RuntimeError("Could not encode replay; check ffmpeg and libx264")


def replay(run, data, device):
    config, heads = restore(run, SPEC, device)
    if config["tiny"]:
        raise ValueError("Replay requires a contiguous fit")
    source = config["manifest"]["source"]
    clip = load(data, source["episode"])
    if clip.identity() != source:
        raise ValueError("Replay recording differs from training")
    start, stop = config["start"], config["stop"]
    rgb = clip.rgb[start:stop]
    target = clip.held[start:stop], clip.degrees[start:stop]
    cached = [json.loads(s) for s in (run / "predictions.jsonl").read_text().splitlines()]
    if [r["t"] for r in cached] != list(range(start, stop)):
        raise ValueError("Missing or misordered cached predictions")
    encoder = FrozenSmolVLM(device, TASK)
    policy = PixelPolicy(
        encoder,
        heads,
        SPEC,
        config,
        gym.spaces.Dict({"agent_0": STANDARD_ACTION_SPACE}),
        {"agent_0": STANDARD_NOOP_ACTION},
        profile=True,
    )
    for _ in range(10):
        policy.act({"agent_0": {"pixels": rgb[0]}})
    policy.reset()
    actions = [policy.act({"agent_0": {"pixels": frame}})["agent_0"] for frame in rgb]
    pred = tuple(
        np.array([[a[k] for k in names] for a in actions], dtype=np.float32)
        for names in (SPEC.buttons, SPEC.axes)
    )
    expected = [r["predicted"] for r in cached]
    same = all(
        [k for k, b in zip(SPEC.buttons, p) if b] == e["held"] for p, e in zip(pred[0], expected, strict=True)
    )
    delta = float(np.max(np.abs(pred[1] - [e["degrees"] for e in expected])))
    metrics = score(SPEC, target, pred)
    latency = np.asarray(policy.timings) * 1000
    timing = dict(
        zip(
            ("prepare", "backbone", "head_decode", "total"),
            np.percentile(latency, [50, 95, 99], axis=0).T.tolist(),
        )
    )
    report = dict(
        passed=same and delta <= 0.01 and passes(metrics),
        same_buttons=same,
        max_delta_deg=delta,
        ms_p50_p95_p99=timing,
        over_125ms=int((latency[:, -1] > 125).sum()),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
    )
    print(report, summary(metrics), flush=True)
    (run / "replay.json").write_text(json.dumps(dict(**report, replay=metrics), indent=2))
    annotate(run / "replay.mp4", rgb, start, target, pred)


def pilot(out, steps, device):
    # Always retain the reference result. If it misses, try one fixed training-set
    # statistic (never a trainable encoder or a statistic from the replay stream).
    for name, start, k in [("tiny", 120, 1), ("tail", 120, 1), ("full", 0, 1), ("full4", 0, 4)]:
        tiny = name == "tiny"
        kw = dict(
            start=start,
            stop=184,
            history=k,
            steps=min(500, steps) if tiny else steps,
            device=device,
            tiny=tiny,
        )
        if not fit(out, out / name, SPEC, **kw):
            fit(out, out / (name + "_centered"), SPEC, center=True, **kw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "cache", "fit", "pilot", "replay"):
        p = commands.add_parser(name)
        if name != "fit":
            p.add_argument("--data", type=Path, default=DATA)
        if name in ("audit", "cache", "pilot"):
            p.add_argument("--episode", type=int, default=9)
        if name != "audit":
            p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
        if name in ("cache", "pilot"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("pilot", "fit"):
            p.add_argument("--steps", type=int, default=3000)
        if name == "fit":
            p.add_argument("cache", type=Path)
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--stop", type=int, default=184)
            p.add_argument("--history", type=int, default=1)
            p.add_argument("--center", action="store_true")
            p.add_argument("--run", required=True)
        if name == "replay":
            p.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        torch.set_num_threads(1)
        fit(
            args.cache,
            args.cache / args.run,
            SPEC,
            start=args.start,
            stop=args.stop,
            history=args.history,
            steps=args.steps,
            device=args.device,
            center=args.center,
        )
    elif args.command == "replay":
        replay(args.run, args.data, args.device)
    else:
        clip = load(args.data, args.episode)
        audit(clip)
        if args.command != "audit":
            extract(clip, SPEC, FrozenSmolVLM(args.device, TASK), args.out)
        if args.command == "pilot":
            torch.set_num_threads(1)
            pilot(args.out, args.steps, args.device)


if __name__ == "__main__":
    main()
