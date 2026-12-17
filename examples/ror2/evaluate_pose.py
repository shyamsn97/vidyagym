"""Score the frozen SCWM transition on paired turns, straight control and G2 validation."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from examples.ror2.branch_episode import END, FORK, command, match
from examples.ror2.train_pose import ANGLES, BUTTONS, DATA, DT, load_g2
from vidyagym.train.wm.pose_flow import PoseConfig, PoseFlow, pose_from_look, wrap


PAIR = Path("examples/ror2/train_fork_1212/live11/pair.npz")
HORIZON = END - FORK
SEEDS = (0, 1, 2)
SIDES = ("left", "right")


def load_pair(path):
    with np.load(path, allow_pickle=False) as pair:
        pos, look = pair["position"], pair["look"]
        stats = match(pos, look, pair["pixels"])
        expected = np.array(
            [[command(t, side) for t in range(END)] for side in (-1, 1)]
        )
        if not stats["matched"] or not np.array_equal(
            expected, np.stack((pair["w"], pair["yaw"]), -1)
        ):
            raise ValueError("Unmatched fork or unexpected control sequence")
    poses = pose_from_look(
        torch.from_numpy(pos).float(), torch.from_numpy(look).float()
    )
    controls = torch.zeros(3, END, len(BUTTONS) + len(ANGLES))
    controls[:, :, BUTTONS.index("w")] = torch.tensor(expected[0, :, 0])
    controls[:2, :, len(BUTTONS)] = torch.tensor(expected[:, :, 1]).deg2rad()
    controls[2, :FORK] = controls[0, :FORK]
    # Canonicalize both the generated prompt and pending command queue.
    return poses[0, : FORK + 1], controls, poses[:, FORK:], stats


def heading(path):
    return wrap(path[..., 1:, 3] - path[..., :-1, 3]).cumsum(-1).rad2deg()


def half_turn(turn, sign):
    hits = torch.where(sign * turn >= 36)[0]
    return int(hits[0]) + 1 if len(hits) else None


def errors(prediction, truth):
    # Include the prompt's final pose in both trajectories.
    angular = wrap(prediction[..., 1:, 3] - truth[..., 1:, 3]).abs().rad2deg()
    position = (prediction[..., 1:, :3] - truth[..., 1:, :3]).norm(dim=-1)
    return angular, position


def score_fork(paths, truth):
    report = {}
    for i, name in enumerate(SIDES):
        yaw, distance = errors(paths[i], truth[i])
        turn, target = heading(paths[i]), heading(truth[i])
        sign = (-1, 1)[i]
        wrong = (paths[i, -1, :3] - truth[1 - i, -1, :3]).norm()
        report[name] = dict(
            turn_deg=turn.tolist(),
            yaw_error_deg=yaw.tolist(),
            position_error=distance.tolist(),
            half_turn_tick=half_turn(turn, sign),
            true_half_turn_tick=half_turn(target, sign),
            wrong_endpoint_error=float(wrong),
            passed=bool(
                sign * turn[-1] > 0
                and abs(turn[-1] - target[-1]) <= 10
                and distance[-1] < wrong
            ),
        )
    straight = heading(paths[2])
    report["straight"] = dict(
        turn_deg=straight.tolist(), passed=bool(straight[-1].abs() <= 5)
    )
    report["passed"] = all(row["passed"] for row in report.values())
    return report


def baselines(prompt, actions, lag):
    """Causal references: no motion, last velocity, and delayed angular integration."""
    start = prompt.size(1) - 1
    horizon = actions.size(1) - start
    hold = prompt[:, -1:].expand(-1, horizon + 1, -1)
    linear = hold.clone()
    velocity = prompt[:, -1, :3] - prompt[:, -2, :3]
    linear[:, 1:, :3] += velocity[:, None] * torch.arange(1, horizon + 1)[None, :, None]
    integrate = linear.clone()
    command_angles = actions[:, start - lag : start - lag + horizon, len(BUTTONS) :]
    integrate[:, 1:, 3:] = wrap(hold[:, :1, 3:] + command_angles.cumsum(1))
    return {"hold": hold, "velocity": linear, "delayed": integrate}


def predict(net, prompt, actions, noise, steps, *, hybrid=False):
    dt = actions.new_full(actions.shape[:2], DT)
    future = net.rollout(
        prompt,
        actions,
        dt,
        noise,
        steps,
        integrate_yaw_index=len(BUTTONS) if hybrid else None,
    )
    return torch.cat((prompt[:, -1:], future), 1)


def paired_predictions(net, prefix, controls, seed, steps):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, HORIZON, 5, generator=g).expand(3, -1, -1)
    prompt = prefix[None].expand(3, -1, -1)
    paths = predict(net, prompt, controls, noise, steps)
    reverse = predict(net, prompt, controls.flip(0), noise, steps).flip(0)
    torch.testing.assert_close(paths, reverse, atol=1e-5, rtol=1e-5)
    hybrid = predict(net, prompt, controls, noise, steps, hybrid=True)
    return paths, hybrid


def plot_turns(out, truth, paired, hybrid):
    """Plot every draw, including failed samples; straight has no recorded future."""
    image = Image.new("RGB", (1440, 616), "white")
    draw = ImageDraw.Draw(image)
    ink, muted, model = "#193149", "#51687a", "#4563c8"

    def text(x, y, label, size=24, color=ink, anchor="lm"):
        draw.text(
            (x, y),
            label,
            font=ImageFont.load_default(size=size),
            fill=color,
            anchor=anchor,
        )

    text(38, 45, "RoR2 steering   /   Heading change in degrees", 37)
    text(38, 98, "Recorded turn or straight target", color=ink)
    text(456, 98, "Learned (3 seeds)", color=model)
    text(745, 98, "Dots: integrated yaw", color="#007457")
    text(1060, 98, "Shaded: 8 command ticks", color=muted)
    real = heading(truth).tolist() + [[0.0] * HORIZON]
    peak = max(
        abs(x)
        for sample in paired.values()
        for side in (*SIDES, "straight")
        for x in sample[side]["turn_deg"]
    )
    limit = max(90, int(np.ceil(peak / 30)) * 30)
    for i, side in enumerate((*SIDES, "straight")):
        left = 80 + 466 * i
        text(left + 186, 159, side.title(), 30, anchor="mm")
        draw.rectangle((left, 198, left + 96, 486), fill="#edf2f7")
        for angle in (-limit, 0, limit):
            y = 342 - angle * 144 / limit
            draw.line((left, y, left + 384, y), fill="#bccbd5", width=2)
            text(left - 7, y, str(angle), 22, muted, "rm")
        for tick in (0, 8, 16, 24, 32):
            text(left + tick * 12, 513, str(tick), 22, muted, "mm")
        curves = [(real[i], ink, 7)] + [
            (v[side]["turn_deg"], model, 3) for v in paired.values()
        ]
        for values, color, width in curves:
            points = [
                (left + t * 12, 342 - angle * 144 / limit)
                for t, angle in enumerate([0.0, *values])
            ]
            draw.line(points, fill=color, width=width)
        # Hybrid yaw is deterministic and identical for all three noise draws.
        for tick, angle in enumerate(hybrid[SEEDS[0]][side]["turn_deg"], 1):
            x, y = left + tick * 12, 342 - angle * 144 / limit
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#007457", outline="white")
    text(720, 555, "Ticks since the fork", 24, anchor="mm")
    text(
        38,
        593,
        "Source: paired game capture and state-only rollouts. Straight is a zero-yaw control, not a third recording.",
        20,
        muted,
    )
    image.save(out / "steering.png")


def validation(net, episodes, steps):
    start = net.config.context - 1
    clips, keys = [], []
    for ep_id, ep in episodes.items():
        for i in range(start, len(ep.actions) - HORIZON + 1, HORIZON):
            keys.append((ep_id, i))
            clips.append(
                (
                    ep.poses[i - start : i + 1],
                    ep.actions[i - start : i + HORIZON],
                    ep.poses[i : i + HORIZON + 1],
                )
            )
    prompt, controls, truth = [torch.stack(xs) for xs in zip(*clips)]
    methods = baselines(prompt, controls, net.config.lag)
    noise = torch.randn(
        len(keys), HORIZON, 5, generator=torch.Generator().manual_seed(0)
    )
    methods["model"] = predict(net, prompt, controls, noise, steps)
    methods["hybrid"] = predict(net, prompt, controls, noise, steps, hybrid=True)
    scores = {}
    for name, paths in methods.items():
        yaw, pos = errors(paths, truth)
        scores[name] = {
            str(t): dict(
                yaw_mae_deg=float(yaw[:, t - 1].mean()),
                position_mean_error=float(pos[:, t - 1].mean()),
            )
            for t in (4, 8, 16, 32)
        }
    return dict(windows=keys, seed=0, scores=scores)


@torch.inference_mode()
def evaluate(args):
    start = time.monotonic()
    checkpoint = args.run / "pose.pt"
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    info = saved["info"]
    if (
        info["actions"] != [*BUTTONS, *ANGLES]
        or info["dt"] != DT
        or info["train_ids"] != list(range(12))
    ):
        raise ValueError("Unexpected checkpoint schema or training split")
    config = PoseConfig(**info["config"])
    net = PoseFlow(config).eval()
    net.load_state_dict(saved["model"])
    prompt, controls, truth, stats = load_pair(args.pair)
    reference = baselines(prompt[None].expand(3, -1, -1), controls, config.lag)
    paired, paths, hybrid = {}, {}, {}
    for seed in SEEDS:
        pred, mixed = paired_predictions(net, prompt, controls, seed, args.flow_steps)
        paths[f"seed_{seed}"] = pred.numpy()
        paths[f"hybrid_{seed}"] = mixed.numpy()
        paired[seed] = score_fork(pred, truth)
        hybrid[seed] = score_fork(mixed, truth)
        print(
            "seed",
            seed,
            {
                side: round(paired[seed][side]["turn_deg"][-1], 2)
                for side in (*SIDES, "straight")
            },
            flush=True,
        )
    val = validation(net, load_g2(args.data, "val"), args.flow_steps)
    passed = sum(row["passed"] for row in paired.values())
    report = dict(
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        pair_sha256=hashlib.sha256(args.pair.read_bytes()).hexdigest(),
        match=stats,
        config=asdict(config),
        flow_steps=args.flow_steps,
        fit=info,
        paired=paired,
        hybrid=hybrid,
        hybrid_passes=sum(row["passed"] for row in hybrid.values()),
        order_check=True,
        paired_passes=passed,
        pose_gate=passed >= 2,
        baselines={k: score_fork(v, truth) for k, v in reference.items()},
        validation=val,
        evaluation_seconds=time.monotonic() - start,
    )
    np.savez_compressed(
        args.run / "trajectories.npz",
        prompt=prompt.numpy(),
        controls=controls.numpy(),
        truth=truth.numpy(),
        **paths,
    )
    (args.run / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    plot_turns(args.run, truth, paired, hybrid)
    print(f"Pose gate: {passed}/{len(SEEDS)} paired samples passed")
    print("Hybrid diagnostic only:", report["hybrid_passes"], "paired passes")
    print(
        "Validation, step 32:",
        {name: scores["32"] for name, scores in val["scores"].items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--pair", type=Path, default=PAIR)
    parser.add_argument("--flow-steps", type=int, default=10)
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
