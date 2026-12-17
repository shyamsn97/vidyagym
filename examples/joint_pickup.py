"""Offline, state-only 5x5 pickup benchmark (multiplayer design §10B).

    python -m examples.joint_pickup --agents 2 --outcome-mode pickup --out runs/pickup

Each run fits one roster and outcome mode from scratch. Importing the fixture
requires only PyTorch; the joint model and trainer are imported by the CLI.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import Tensor
from torch.utils.data import Dataset


MOVES = ((0, 0), (0, -1), (1, 0), (0, 1), (-1, 0))
TIMEOUT = 16
FPS = 8.0


def _families(agents: int, seed: int, split: str):
    """Partition geometry before assigning ranks, moves or take branches."""
    rng = random.Random(seed)
    cells = list(product(range(5), repeat=2))
    starts = []
    for x, y in cells:
        # Reverse a legal arrival to enumerate distinct contest starts.
        near = [
            (x - dx, y - dy, m) for m, (dx, dy) in enumerate(MOVES) if 0 <= x - dx < 5 and 0 <= y - dy < 5
        ]
        far = [(u, v) for u, v in cells if abs(x - u) + abs(y - v) > 1]
        # A one-to-one replacement preserves split isolation even for misses.
        replacements = dict(zip(near, rng.sample(far, len(near))))
        for runners in product(near, repeat=agents):
            starts.append(((x, y), runners, replacements))
    rng.shuffle(starts)
    for i, (item, runners, replacements) in enumerate(starts[:384]):
        if i % agents == 0:
            order = rng.sample(range(agents), agents)
        ranks = [(rank + i) % agents for rank in order]
        if (i < 128) != (split == "val"):
            continue
        state = [[x, y, rank, 0] for (x, y, _), rank in zip(runners, ranks)]
        moves = [m for _, _, m in runners]
        yield state, item, moves

        # Extra matched negatives: some runners cannot reach the item even
        # in one move, or could have reached it but moved the wrong way.
        if rng.random() < 0.75:
            missed = rng.sample(range(agents), rng.randint(1, agents))
            state = [row.copy() for row in state]
            moves = moves.copy()
            for j in missed:
                if rng.randrange(2):
                    state[j][:2] = replacements[runners[j]]
                    moves[j] = rng.randrange(5)
                else:
                    moves[j] = 0 if moves[j] else (2 if item[0] < 4 else 4)
            yield state, item, moves


def observe(state: Tensor, viewer: int) -> Tensor:
    """Player view of [..., A, 4]; item data is public and passed separately."""
    visible = state.clone()
    visible[..., :, 3] = 0
    visible[..., viewer, 3] = state[..., viewer, 3]
    return visible


class PickupWindows(Dataset):
    """Contiguous take masks per family: neither, A, B, A+B, then higher bits.

    Tick one is the matched decision. For longer windows non-winners wait
    until the window ends or tick 16; a short window is not a truncation.
    A claim freezes the final observation and invalidates the trailing ticks.
    """

    def __init__(self, *, agents: int = 2, seed: int = 11, split: str = "train", length: int = 1):
        if agents not in (2, 4) or split not in ("train", "val") or not 1 <= length <= TIMEOUT:
            raise ValueError("Expected 2 or 4 agents, split train or val, and length 1..16")
        self.agents = agents
        self.branches = 1 << agents
        starts, items, moves = zip(*_families(agents, seed, split))
        self.families = len(starts)
        n = self.families * self.branches
        initial = torch.tensor(starts, dtype=torch.float32).repeat_interleave(self.branches, 0)
        item = torch.tensor(items, dtype=torch.float32).repeat_interleave(self.branches, 0)
        disc = torch.zeros(n, length, agents, 2, dtype=torch.long)
        disc[:, 0, :, 0] = torch.tensor(moves).repeat_interleave(self.branches, 0)
        disc[:, 0, :, 1] = (torch.arange(n)[:, None] >> torch.arange(agents)) & 1

        xy = (initial[..., :2] + torch.tensor(MOVES)[disc[:, 0, :, 0]]).clamp(0, 4)
        eligible = (xy == item[:, None]).all(-1) & disc[:, 0, :, 1].bool()
        ranks = initial[..., 2].masked_fill(~eligible, agents)
        claimed = eligible.any(-1)
        winner = (ranks.argmin(-1) + 1) * claimed
        reward = torch.zeros(n, length, agents)
        reward[:, 0] = winner[:, None] == torch.arange(1, agents + 1)
        state = initial[:, None].repeat(1, length + 1, 1, 1)
        state[:, 1:, :, :2] = xy[:, None]
        state[:, 1:, :, 3] = reward[:, :1]
        entities = torch.ones(n, length + 1, 1, 3)
        entities[..., :2] = item[:, None, None]
        entities[:, 1:, 0, 2] = (~claimed)[:, None]
        claim_target = torch.zeros(n, length, 1, dtype=torch.long)
        claim_target[:, 0, 0] = winner
        terminated = claim_target[..., 0] != 0
        truncated = torch.zeros_like(terminated)
        if length == TIMEOUT:
            truncated[:, -1] = ~claimed
        valid = torch.ones_like(terminated)
        valid[:, 1:] = (~claimed)[:, None]
        self.data = {
            "state": state,
            "entities": entities,
            "disc": disc,
            "cont": torch.empty(n, length, agents, 0),
            "dt": valid.float() / FPS,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "valid": valid,
            "claim_target": claim_target,
        }

    def __len__(self) -> int:
        return self.families * self.branches

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {key: value[index] for key, value in self.data.items()}


def _rate(correct: Tensor, mask: Tensor) -> float | None:
    return float(correct[mask].double().mean()) if mask.any() else None


def counterfactual_metrics(claim: Tensor, target: Tensor) -> dict:
    """Score both ends of changed pairs, holding all but B's take fixed."""
    # Each consecutive quartet fixes the take bits of C and D (if present).
    before, after = target.reshape(-1, 4).split(2, dim=1)
    off_ok, on_ok = (claim == target).reshape(-1, 4).split(2, dim=1)
    changed = before != after
    return {
        "counterfactual_pairs": int(changed.sum()),
        "counterfactual_accuracy": _rate(off_ok & on_ok, changed),
    }


@torch.inference_mode()
def evaluate(model, train: PickupWindows, val: PickupWindows) -> dict:
    """One-step only: the model receives no post-action observations or labels."""
    model.eval()
    batch = val.data
    memory = model.init_memory(init_state=batch["state"][:, 0], entities=batch["entities"][:, 0])
    out, nxt = model.step(
        memory, batch["disc"][:, 0], batch["cont"][:, 0], dt=batch["dt"][:, 0], decode=False
    )
    claim = out.claim[:, 0]
    target = batch["claim_target"][:, 0, 0]
    correct = claim == target
    attempt = batch["disc"][:, 0, :, 1].bool().any(-1)
    ended = batch["terminated"][:, 0]
    stop = out.done[:, 0] >= 0.5
    truth = batch["reward"][:, 0]
    error = (out.reward[..., 0] - truth).abs()
    baseline = train.data["reward"][:, 0].mean(0)
    inventory = nxt.state[..., 3]
    expected = claim[:, None] == torch.arange(1, val.agents + 1)
    return {
        "horizon": 1,
        "families": val.families,
        "branches": len(val),
        "claim_accuracy": float(correct.double().mean()),
        "attempts": int(attempt.sum()),
        "attempt_accuracy": _rate(correct, attempt),
        "unreachable_attempts": int((attempt & ~ended).sum()),
        "unreachable_accuracy": _rate(correct, attempt & ~ended),
        **counterfactual_metrics(claim, target),
        "duplicate_claims": int(((inventory > 0.5).sum(-1) > 1).sum()),
        "inventory_claim_mismatches": int((inventory != expected).any(-1).sum()),
        "xy_mae": float((nxt.state[..., :2] - batch["state"][:, 1, :, :2]).abs().mean()),
        "reward_mae": float(error.mean()),
        "return_mae": float(error.mean()),  # one tick
        "zero_reward_mae": float(truth.abs().mean()),
        "train_mean_reward_mae": float((truth - baseline).abs().mean()),
        "true_ends": int(ended.sum()),
        "non_ends": int((~ended).sum()),
        "false_early_stops": int((stop & ~ended).sum()),
        "missed_ends": int((~stop & ended).sum()),
        "end_precision": _rate(ended, stop),
        "end_recall": _rate(stop, ended),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--out", type=Path, default=Path("runs/pickup"))
    parser.add_argument("--agents", type=int, choices=(2, 4), default=2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--outcome-mode", choices=("pickup", "learned"), default="pickup")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.steps, args.max_seconds, args.batch_size, args.lr)):
        parser.error("Steps, time budget, batch size and learning rate must be finite and positive")

    from vidyagym.train.wm import WorldModelTrainer
    from vidyagym.train.wm.joint import JointConfig, JointWorldModel

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train = PickupWindows(agents=args.agents, seed=args.seed)
    val = PickupWindows(agents=args.agents, seed=args.seed, split="val")
    config = dict(
        dim=64,
        layers=2,
        heads=4,
        context=16,
        hubs=4,
        agent_ids=list("ABCD"[: args.agents]),
        disc_heads=[5, 2],
        disc_names=["move", "take"],
        cont_names=[],
        view_owners=[],
        state_dim=4,
        entity_dim=3,
        pickup=True,
        outcome_mode=args.outcome_mode,
        video_fps=FPS,
    )
    model = JointWorldModel(JointConfig(**config))
    trainer = WorldModelTrainer(model, device="cpu", lr=args.lr)
    started = time.monotonic()
    history = trainer.fit(train, steps=args.steps, batch_size=args.batch_size, max_seconds=args.max_seconds)
    report = {
        **vars(args),
        "out": str(args.out),
        "device": "cpu",
        "fit_seconds": time.monotonic() - started,
        "completed_steps": len(history),
        "status": "complete" if len(history) == args.steps else "incomplete",
        "last_train": history[-1] if history else None,
        "held_out": evaluate(model, train, val),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, args.out / "checkpoint.pt")
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
