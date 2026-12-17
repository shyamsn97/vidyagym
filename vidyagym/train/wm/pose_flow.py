"""Single-view pose transition pilot. Poses are xyz, yaw, pitch in game units/radians."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def wrap(angle: Tensor) -> Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def pose_from_look(position: Tensor, look: Tensor) -> Tensor:
    if position.shape != look.shape or look.size(-1) != 3:
        raise ValueError("Expected matching xyz and look vectors")
    if not (torch.isfinite(position).all() and torch.isfinite(look).all()):
        raise ValueError("Non-finite observation")
    if (look.norm(dim=-1) < 1e-6).any():
        raise ValueError("Invalid look vector")
    x, y, z = look.unbind(-1)
    angles = torch.stack((torch.atan2(x, z), torch.atan2(y, torch.hypot(x, z))), -1)
    return torch.cat((position, angles), -1)


def _rotate(xyz: Tensor, yaw: Tensor) -> Tensor:
    x, y, z = xyz.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x + s * z, y, c * z - s * x), -1)


def pose_delta(before: Tensor, after: Tensor) -> Tensor:
    """Express translation in the old heading's frame, independent of world origin."""
    local = _rotate(after[..., :3] - before[..., :3], -before[..., 3])
    return torch.cat((local, wrap(after[..., 3:] - before[..., 3:])), -1)


def apply_delta(before: Tensor, delta: Tensor) -> Tensor:
    pos = before[..., :3] + _rotate(delta[..., :3], before[..., 3])
    yaw, pitch = (before[..., 3:] + delta[..., 3:]).unbind(-1)
    return torch.cat(
        (pos, torch.stack((wrap(yaw), pitch.clamp(-torch.pi / 2, torch.pi / 2)), -1)),
        -1,
    )


@dataclass(frozen=True)
class PoseConfig:
    action_dim: int
    width: int = 512
    depth: int = 9
    heads: int = 8
    context: int = 16
    lag: int = 2

    def __post_init__(self):
        if not 0 <= self.lag < self.context or self.context < 2:
            raise ValueError("Context must include the action delay")


class PoseFlow(nn.Module):
    """Clean causal state history, followed by an independent flow velocity at each tick."""

    def __init__(self, config: PoseConfig):
        super().__init__()
        self.config = config
        d = config.width
        self.register_buffer("mean", torch.zeros(5))
        self.register_buffer("scale", torch.ones(5))
        self.register_buffer("action_scale", torch.ones(config.action_dim))
        # Last motion, pitch, and the queue of outgoing controls with durations.
        inputs = 6 + (config.action_dim + 1) * (config.lag + 1)
        self.embed = nn.Linear(inputs, d)
        self.position = nn.Parameter(torch.randn(config.context, d) * 0.01)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d,
                config.heads,
                4 * d,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.depth)
        )
        self.norm = nn.LayerNorm(d)
        self.velocity = nn.Sequential(
            nn.Linear(d + 6, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, 5),
        )
        self.register_buffer(
            "mask", torch.ones(config.context, config.context, dtype=torch.bool).triu(1)
        )

    @torch.no_grad()
    def fit_stats(self, deltas: Tensor, actions: Tensor):
        """Supply each valid training transition once, not overlapping windows."""
        self.mean.copy_(deltas.mean(0))
        self.scale.copy_(deltas.std(0, correction=0).clamp_min(1e-6))
        self.action_scale.copy_(actions.square().mean(0).sqrt().clamp_min(0.1))

    def encode(self, poses: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        # All inputs have [batch, time, ...]; a[t] is issued at pose[t].
        length = poses.size(1)
        if (
            length > self.config.context
            or poses.shape[:2] != actions.shape[:2]
            or dt.shape != actions.shape[:2]
        ):
            raise ValueError("Invalid pose/action/duration alignment")
        prev = pose_delta(poses[:, :-1], poses[:, 1:])
        motion = F.pad((prev - self.mean) / self.scale, (0, 0, 1, 0))
        controls = torch.cat((actions / self.action_scale, dt.unsqueeze(-1)), -1)
        queue = [
            F.pad(controls, (0, 0, i, 0))[:, :length]
            for i in range(self.config.lag + 1)
        ]
        x = self.embed(torch.cat((motion, poses[..., 4:], *queue), -1))
        x = x + self.position[:length]
        for block in self.blocks:
            x = block(x, src_mask=self.mask[:length, :length])
        return self.norm(x)

    def loss(self, poses: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        h = self.encode(poses[:, :-1], actions, dt)
        target = (pose_delta(poses[:, :-1], poses[:, 1:]) - self.mean) / self.scale
        noise = torch.randn_like(target)
        u = torch.rand_like(target[..., :1])
        v = self.velocity(torch.cat((h, noise.lerp(target, u), u), -1))
        # Window boundaries lack pending actions. Don't supervise those targets.
        return (v - (target - noise))[:, self.config.lag :].square().mean()

    @torch.no_grad()
    def rollout(
        self,
        prompt: Tensor,
        actions: Tensor,
        dt: Tensor,
        noise: Tensor,
        steps: int,
        *,
        integrate_yaw_index: int | None = None,
    ) -> Tensor:
        """Batched open loop. Optional hybrid uses a delayed relative-radian input for yaw."""
        start = prompt.size(1) - 1
        if start < self.config.lag or steps < 1 or actions.size(1) <= start:
            raise ValueError(
                "Need sufficient prompt, future actions and positive flow steps"
            )
        if (
            noise.shape != (*actions[:, start:].shape[:2], 5)
            or dt.shape != actions.shape[:2]
        ):
            raise ValueError("Noise and durations must match rollout horizon")
        poses = prompt
        for t in range(start, actions.size(1)):
            window = slice(max(0, t + 1 - self.config.context), t + 1)
            h = self.encode(poses[:, window], actions[:, window], dt[:, window])[:, -1]
            x = noise[:, t - start]
            for i in range(steps):
                u = torch.full_like(x[:, :1], i / steps)
                x = x + self.velocity(torch.cat((h, x, u), -1)) / steps
            delta = self.mean + self.scale * x
            if integrate_yaw_index is not None:
                # Intervention before feedback, not a correction from recorded poses.
                delta[:, 3] = actions[:, t - self.config.lag, integrate_yaw_index]
            next_pose = apply_delta(poses[:, -1], delta)
            poses = torch.cat((poses, next_pose[:, None]), 1)
        return poses[:, start + 1 :]
