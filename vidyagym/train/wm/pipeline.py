"""Backend-independent fitting and closed-loop evaluation."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vidyagym.data import VidyaDataset
from vidyagym.data.windows import episode_dt
from vidyagym.train.wm.codecs import ImageCodec
from vidyagym.train.wm.core import BaseWorldModel
from vidyagym.train.wm.joint import JointWorldModel
from vidyagym.train.wm.predictor import VisualWorldModel
from vidyagym.train.wm.wddq import WDDQWorldModel


IMAGE_BACKENDS = {
    "wddq": WDDQWorldModel,
    "predictor": VisualWorldModel,
    "joint": JointWorldModel,
}


def world_model(
    architecture: str,
    dataset: VidyaDataset,
    codec: ImageCodec | None = None,
    *,
    condition_state: bool = False,
    **options,
) -> BaseWorldModel:
    """Build from recorded action metadata. State is opt-in even when recorded."""
    if architecture not in IMAGE_BACKENDS:
        raise ValueError(
            f"Unknown image backend {architecture!r}; choose from {list(IMAGE_BACKENDS)}"
        )
    if not len(dataset):
        raise ValueError("Expected a nonempty VidyaDataset")
    if "state_dim" in options:
        raise ValueError("Use condition_state=True to infer the recorded state schema")
    if architecture == "joint":
        return JointWorldModel.from_dataset(
            dataset, codec, condition_state=condition_state, **options
        )
    if condition_state:
        if not getattr(IMAGE_BACKENDS[architecture], "supports_state", False):
            raise ValueError(f"{architecture} does not support state conditioning")
        dim = int(dataset.info.get("state_dim", 0))
        if not dataset.info.get("has_state") or dim <= 0:
            raise ValueError("State conditioning requires recorded observation state")
        options["state_dim"] = dim
    if codec is None:
        raise ValueError("Image backends require a codec")
    return IMAGE_BACKENDS[architecture].from_dataset(dataset, codec, **options)


class TransitionWindows(Dataset):
    """Compact index over full-observation shards, including the reset transition.

    Each row has L+1 observations, L outgoing controls and elapsed seconds.
    Endings are allowed on the last transition only; a timeout isn't a death.
    """

    def __init__(self, dataset, cache: Path, config, *, split: str, length: int):
        if length < 1:
            raise ValueError("Window length must be positive")
        self.length = length
        self.rows = []
        self.episodes = {}
        self.terminals = 0
        for index, meta in enumerate(dataset.episodes):
            if meta["split"] != split:
                continue
            ep = dataset.read_episode(index)
            n = ep.n_transitions
            if (
                ep.schema_version < 2
                or ep.n_obs != n + 1
                or ep.agent_ids != list(config.agent_ids)
            ):
                raise ValueError(
                    "Expected matching single-agent v2 episodes with T+1 observations"
                )
            if n < length:
                continue
            if ep.disc_action.shape != (
                n,
                1,
                len(config.disc_heads),
            ) or ep.cont_action.shape != (n, 1, config.cont_dim):
                raise ValueError(f"Action schema mismatch in episode {ep.episode_idx}")
            # Copy-on-write mapping: slice only requested frames, never change the cache.
            z = np.load(
                cache / f"ep_{ep.episode_idx:06d}.npy",
                mmap_mode="c",
                allow_pickle=False,
            )
            tokens = (config.frame_hw[0] // 32) * (config.frame_hw[1] // 32)
            if z.shape != (n + 1, 1, tokens, ImageCodec.latent_channels):
                raise ValueError(
                    "Expected single-view ImageCodec shards with include_reset=True"
                )
            data = dict(
                z=z[:, 0],
                disc=ep.disc_action[:, 0],
                cont=ep.cont_action[:, 0],
                dt=episode_dt(ep, config.video_fps),
                terminated=ep.terminated,
                truncated=ep.truncated,
            )
            if config.state_dim:
                if not ep.has_state or ep.state.shape != (n + 1, 1, config.state_dim):
                    raise ValueError(
                        f"Missing or incompatible observation state in episode {ep.episode_idx}"
                    )
                data["state"] = ep.state[:, 0]
            if getattr(config, "predict_outcomes", False):
                if not ep.has_reward:
                    raise ValueError(
                        f"Missing reward supervision in episode {ep.episode_idx}"
                    )
                data["reward"] = ep.reward[:, 0]
            self.episodes[ep.episode_idx] = {
                key: torch.from_numpy(x) for key, x in data.items()
            }
            run = 0
            for i, valid in enumerate(ep.valid):
                run = run + 1 if valid else 0
                if run >= length:
                    self.rows.append((ep.episode_idx, i + 1 - length))
                    self.terminals += int(ep.terminated[i])
                if ep.terminated[i] or ep.truncated[i] or ep.done[i]:
                    run = 0
        if not self.rows:
            raise ValueError(f"No usable {split} windows of length {length}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        episode, start = self.rows[index]
        end = start + self.length
        return {
            name: value[start : end + int(name in ("z", "state"))]
            for name, value in self.episodes[episode].items()
        }


class WorldModelTrainer:
    """Share optimizer, batching and rollout logic; backends own their objectives."""

    def __init__(self, model: BaseWorldModel, *, device="cpu", lr=3e-4):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=lr
        )

    def fit(
        self,
        windows,
        *,
        steps: int,
        batch_size: int = 1,
        max_seconds: float | None = None,
    ):
        if steps < 1 or batch_size < 1:
            raise ValueError("Expected positive steps and batch size")
        if max_seconds is not None and (
            not math.isfinite(max_seconds) or max_seconds <= 0
        ):
            raise ValueError("Expected a positive finite training time budget")
        if not len(windows):
            raise ValueError("No training windows")
        started = time.monotonic()
        loader = DataLoader(windows, batch_size=batch_size, shuffle=True)
        if hasattr(self.model.config, "outcomes_validated"):
            self.model.config.outcomes_validated = False
        self.model.train()
        history = []
        while len(history) < steps:
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                self.optimizer.zero_grad(set_to_none=True)
                loss, metrics = self.model.training_step(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0, error_if_nonfinite=True
                )
                self.optimizer.step()
                if metrics.get("agent_bce_count", 0) > 0:
                    self.model.config.has_agent_end_labels = True
                history.append(
                    {"loss": loss.item(), **{k: float(v) for k, v in metrics.items()}}
                )
                if (
                    max_seconds is not None
                    and time.monotonic() - started >= max_seconds
                ):
                    return history
                if len(history) == steps:
                    break
        return history

    @torch.no_grad()
    def evaluate(self, batch, *, sample_steps=10):
        """Roll forward from one seed, never teacher-force later frames or states."""
        self.model.eval()
        batch = {k: v.to(self.device) for k, v in batch.items()}
        if isinstance(self.model, JointWorldModel):
            return evaluate_joint(self.model, batch)
        z = batch["z"].float()
        state = batch.get("state")
        mem = self.model.init_memory(
            z[:, :1], is_latent=True, init_state=None if state is None else state[:, 0]
        )
        outputs = []
        for i in range(z.size(1) - 1):
            out, mem = self.model.step(
                mem,
                batch["disc"][:, i],
                batch["cont"][:, i],
                dt=batch["dt"][:, i],
                steps=sample_steps,
                decode=False,
            )
            outputs.append(out)
        generated = torch.cat([out.z_next for out in outputs], dim=1)
        metrics = {
            "rollout_mse": (generated - z[:, 1:]).square().mean().item(),
            "repeat_seed_mse": (z[:, :1] - z[:, 1:]).square().mean().item(),
        }
        if state is not None:
            predicted = torch.cat([out.state for out in outputs], dim=1)
            metrics["state_mae"] = (predicted - state[:, 1:]).abs().mean().item()
        if "reward" in batch:
            reward = torch.cat([out.reward[:, 0] for out in outputs], dim=1)
            done = torch.cat([out.done for out in outputs], dim=1)
            metrics["reward_mae"] = (reward - batch["reward"]).abs().mean().item()
            metrics["zero_reward_mae"] = batch["reward"].abs().mean().item()
            metrics["terminal_events"] = int(batch["terminated"].sum())
            if metrics["terminal_events"]:
                metrics["termination_brier"] = (
                    (done - batch["terminated"].float()).square().mean().item()
                )
            metrics["false_stops"] = int(
                ((done >= 0.5) & ~batch["terminated"].bool()).sum()
            )
        return metrics, generated


@torch.no_grad()
def evaluate_joint(model, batch, *, train_reward_mean=None):
    """Replay only scheduled actions and durations. Score known targets after rollout."""

    def seed(key):
        return batch[key][:, 0] if key in batch else None

    if "view_known" in batch and not seed("view_known").all():
        raise ValueError("All tracked views must have a valid seed")
    mem = model.init_memory(
        seed("z"),
        is_latent=True,
        init_state=seed("state"),
        entities=seed("entities"),
        present=seed("present"),
        entity_exists=seed("entity_exists"),
    )
    steps = []
    for i in range(batch["dt"].size(1)):
        out, mem = model.step(
            mem,
            batch["disc"][:, i],
            batch["cont"][:, i],
            dt=batch["dt"][:, i],
            decode=False,
            eligible=batch["eligible"][:, i] if "eligible" in batch else None,
        )
        steps.append(out)
    valid = batch.get("valid", torch.ones_like(batch["dt"], dtype=torch.bool))
    metrics = {}
    generated = None
    if mem.z is not None:
        generated = torch.stack([s.z_next for s in steps], dim=1)
        target = batch["z"].float()[:, 1:]
        known = valid[..., None].expand(target.shape[:3])
        if "view_known" in batch:
            known = known & batch["view_known"][:, 1:]
        for key, prediction in (
            ("rollout_mse", generated),
            ("repeat_seed_mse", seed("z")[:, None]),
        ):
            errors = (prediction - target).square().mean((-1, -2))
            if known.any():
                metrics[key] = errors[known].mean().item()
            for horizon in (1, 4, 8, 16):
                if horizon <= errors.size(1) and known[:, horizon - 1].any():
                    mask = known[:, horizon - 1]
                    metrics[f"{key}_at_{horizon}"] = (
                        errors[:, horizon - 1][mask].mean().item()
                    )
    if mem.state is not None:
        states = torch.cat([s.state for s in steps], dim=1)
        known = valid[..., None].expand(states.shape[:3])
        if "present" in batch:
            known = known & batch["present"][:, 1:]
        if known.any():
            metrics["state_mae"] = (
                (states - batch["state"][:, 1:])[known].abs().mean().item()
            )
    if model.config.predict_outcomes:
        if "reward" in batch:
            prediction = torch.cat([s.reward for s in steps], dim=-1).transpose(1, 2)
            target = batch["reward"]
            known = valid[..., None].expand_as(target) & batch.get("reward_known", True)
            if known.any():
                metrics["reward_mae"] = (prediction - target)[known].abs().mean().item()
                metrics["zero_reward_mae"] = target[known].abs().mean().item()
                if train_reward_mean is not None:
                    metrics["train_mean_reward_mae"] = (
                        (target - train_reward_mean)[known].abs().mean().item()
                    )
        known = valid & batch.get("end_known", True)
        done = torch.cat([s.done for s in steps], dim=1)[known]
        labels = batch["terminated"][known]
        metrics["terminal_events"] = int(labels.sum())
        metrics["false_stops"] = int(((done >= 0.5) & ~labels).sum())
        if labels.any() and (~labels).any():
            metrics["termination_brier"] = (
                (done - labels.float()).square().mean().item()
            )
    return metrics, generated
