"""Train the state-only SCWM steering pilot on the 8 Hz RoR2 G2 recording."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from vidyagym.data import VidyaDataset
from vidyagym.train.wm.pose_flow import PoseConfig, PoseFlow, pose_delta, pose_from_look


BUTTONS = (
    "w",
    "a",
    "s",
    "d",
    "space",
    "shift",
    "ctrl",
    "r",
    "e",
    "q",
    "mouse_left",
    "mouse_right",
)
ANGLES = ("yaw", "pitch")
DT = 1 / 8
DATA = Path("examples/ror2/train_drift_1212/dataset_g2/dataset_g2")


@dataclass
class Episode:
    poses: Tensor
    actions: Tensor


def load_g2(path, split):
    ds = VidyaDataset(path, split=split)
    if ds.info.get("env_id") != "ror2/stage" or ds.info.get("decision_hz") != 8:
        raise ValueError("Expected the 8 Hz G2 stage dataset")
    buttons = [ds.info["disc_names"].index(k) for k in BUTTONS]
    angles = [ds.info["cont_names"].index(k) for k in ANGLES]
    expected = list(range(12)) if split == "train" else list(range(12, 16))
    if [e["episode_idx"] for e in ds.episodes] != expected:
        raise ValueError(f"Unexpected G2 {split} split")
    episodes = {}
    for i in range(len(ds)):
        row = ds.read_episode(i, load_video=False)
        if (
            row.schema_version != 2
            or row.state.shape != (row.n_transitions + 1, 1, 37)
            or not row.valid.all()
            or row.done[:-1].any()
        ):
            raise ValueError(
                f"Expected contiguous G2 v2 transitions in episode {row.episode_idx}"
            )
        # G2 plugin state dict flattened in sorted-key order. Never use privileged fields.
        s = torch.from_numpy(row.state[:, 0])
        if not torch.allclose(s[:, 20:23].norm(dim=-1), torch.ones(len(s)), atol=1e-4):
            raise ValueError("G2 look field does not contain unit vectors")
        pose = pose_from_look(s[:, 25:28], s[:, 20:23])
        keys = torch.from_numpy(row.disc_action[:, 0][:, buttons]).float()
        mouse = torch.from_numpy(row.cont_action[:, 0][:, angles]).deg2rad()
        episodes[row.episode_idx] = Episode(pose, torch.cat((keys, mouse), -1))
    return episodes


def yaw_correlations(episodes, max_lag=5):
    pairs = []
    for ep in episodes.values():
        turn = pose_delta(ep.poses[:-1], ep.poses[1:])[:, 3]
        pairs.append((ep.actions[:, len(BUTTONS)], turn))
    result = []
    for lag in range(max_lag + 1):
        a = torch.cat([x[: len(x) - lag] for x, _ in pairs])
        b = torch.cat([y[lag:] for _, y in pairs])
        result.append(float(np.corrcoef(a.numpy(), b.numpy())[0, 1]))
    if not np.isfinite(result).all():
        raise ValueError("Need varied training yaw to estimate response time")
    return result


def windows(episodes, length):
    # Slice each episode independently so no batch element crosses a reset.
    def stack(field, size):
        return torch.cat(
            [
                getattr(e, field).unfold(0, size, 1).transpose(1, 2)
                for e in episodes.values()
            ]
        )

    return stack("poses", length + 1), stack("actions", length)


def fit(args):
    torch.manual_seed(args.seed)
    train = load_g2(args.data, "train")
    corr = yaw_correlations(train)
    config = PoseConfig(len(BUTTONS) + len(ANGLES), lag=int(np.argmax(corr)))
    net = PoseFlow(config)
    deltas = torch.cat([pose_delta(e.poses[:-1], e.poses[1:]) for e in train.values()])
    net.fit_stats(deltas, torch.cat([e.actions for e in train.values()]))
    poses, actions = [x.to(args.device) for x in windows(train, config.context)]
    net.to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    info = dict(
        config=asdict(config),
        parameters=sum(p.numel() for p in net.parameters()),
        train_ids=list(train),
        train_transitions=len(deltas),
        yaw_correlations=corr,
        actions=[*BUTTONS, *ANGLES],
        dt=DT,
        seed=args.seed,
        device=args.device,
        lr=args.lr,
        batch=args.batch,
        max_seconds=args.seconds,
        max_steps=args.steps,
    )
    print(json.dumps(info), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    log = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(poses), (args.batch,), device=args.device)
        p, a = poses[idx], actions[idx]
        opt.zero_grad(set_to_none=True)
        loss = net.loss(p, a, a.new_full(a.shape[:2], DT))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        value = loss.item()  # synchronize accelerator before checking the time cap
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite training loss at update {step}")
        elapsed = time.monotonic() - start
        if (
            step == 1
            or step % 100 == 0
            or elapsed >= args.seconds
            or step == args.steps
        ):
            log.append(dict(step=step, loss=value, seconds=elapsed))
            print(log[-1], flush=True)
        if elapsed >= args.seconds:
            break
    info.update(updates=step, fit_seconds=elapsed, log=log)
    torch.save(dict(info=info, model=net.cpu().state_dict()), args.out / "pose.pt")
    (args.out / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=180)
    args = parser.parse_args()
    if min(args.steps, args.seconds, args.batch, args.lr) <= 0:
        parser.error("Training limits, learning rate and batch size must be positive")
    fit(args)
