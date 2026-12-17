"""State-only multiplayer flow. No renderer, codec or game-specific fields."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .joint import JointConfig, _Block, _mean, joint_controls
from .reward import SymexpTwohot, symlog


class DeltaFlow(nn.Module):
    """Conditional velocity for one record type, in standardized delta coordinates."""

    def __init__(self, dim, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.velocity = nn.Sequential(
            nn.Linear(dim + width + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, width),
        )

    @torch.no_grad()
    def fit_stats(self, deltas):
        if not len(deltas) or not torch.isfinite(deltas).all():
            raise ValueError("Need finite training deltas")
        self.mean.copy_(deltas.mean(0))
        self.std.copy_(deltas.std(0, correction=0).clamp_min(1e-5))

    def loss(self, h, delta, mask):
        delta = delta.masked_fill(~mask[..., None], 0)
        target = (delta - self.mean) / self.std
        eps = torch.randn_like(target)
        t = torch.rand_like(target[..., :1])
        pred = self.velocity(torch.cat([h, eps.lerp(target, t), t], -1))
        return _mean((pred - (target - eps)).square().mean(-1), mask)

    def sample(self, h, noise, steps):
        x = noise
        for i in range(steps):
            t = torch.full_like(x[..., :1], i / steps)
            x = x + self.velocity(torch.cat([h, x, t], -1)) / steps
        return self.mean + self.std * x


class SharedStateFlow(nn.Module):
    """Encode all records together, then sample exactly one update per record.

    Inputs are causal histories [B,T,record,field]. An optional rollout-local
    cache consumes only new rows, up to one full context without eviction.
    """

    def __init__(self, config: JointConfig, *, delta_head=DeltaFlow):
        super().__init__()
        if not config.state_dim or config.pickup:
            raise ValueError("Expected continuous player records, not pickup rules")
        self.config = config
        d = config.dim
        widths = {"state": config.state_dim}
        if config.entity_dim:
            widths["entities"] = config.entity_dim
        self.inputs = nn.ModuleDict({k: nn.Linear(w, d) for k, w in widths.items()})
        self.flows = nn.ModuleDict({k: delta_head(d, w) for k, w in widths.items()})
        self.actions = nn.Linear(sum(config.disc_heads) + config.cont_dim + 1, d)
        self.time = nn.Linear(1, d)
        self.world = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)
        self.hubs = nn.Parameter(torch.randn(1, config.hubs, d) * 0.02)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("slopes", torch.logspace(-2, 0, config.heads))

    @torch.no_grad()
    def fit_stats(self, episodes):
        """Iterable of unbatched, non-overlapping training episodes from JointWindows."""
        episodes = list(episodes)
        for key, head in self.flows.items():
            values = []
            for ep in episodes:
                live = ep["present" if key == "state" else "entity_exists"]
                mask = live[:-1] & live[1:] & ep["valid"][:, None]
                values.append(ep[key].float().diff(dim=0)[mask])
            if not values:
                raise ValueError("No training episodes")
            head.fit_stats(torch.cat(values))

    def forward(self, records, controls, *, cache=None):
        c = self.config
        dt = controls["dt"].float()
        b, t = dt.shape
        present = records["present"]
        if not t or present.shape[:2] != (b, t) or not present.size(2):
            raise ValueError(
                "Expected one outgoing control per state and nonempty roster"
            )
        eligible = controls.get("eligible", present) & present
        action = joint_controls(
            controls["disc"], controls["cont"], eligible, c.disc_heads
        )
        time = self.time((dt * c.video_fps).log()[..., None])
        tokens = [self.world.expand(b, t, 1, -1)]
        masks = [torch.ones_like(present[..., :1])]
        for key, layer in self.inputs.items():
            live = present if key == "state" else records["entity_exists"]
            value = records[key].masked_fill(~live[..., None], 0)
            x = layer(symlog(value.float()))
            if key == "state":
                x = x + self.actions(action)
            tokens.append(x)
            masks.append(live)
        live = torch.cat(masks, 2)
        x = (torch.cat(tokens, 2) + time[:, :, None]).masked_fill(~live[..., None], 0)
        hubs = self.hubs.expand(b * t, -1, -1)
        if cache is not None:
            if torch.is_grad_enabled():
                raise ValueError("State history caching is inference only")
            if "dt" in cache:
                dt = torch.cat((cache["dt"], dt), dim=1)
            if dt.size(1) > c.context:
                raise ValueError("Cached history must fit the model context")
            cache["dt"] = dt
        stamp = dt.cumsum(1)
        age = stamp[:, -t:, None] - stamp[:, None, :]
        idx = torch.arange(dt.size(1), device=dt.device)
        lag = idx[-t:, None] - idx[None, :]
        bias = -age[:, None] * c.video_fps * self.slopes[None, :, None, None]
        bias = bias.masked_fill((lag < 0) | (lag >= c.context), -torch.inf)
        for i, block in enumerate(self.blocks):
            past = cache.get(i) if cache is not None else None
            x, hubs, kv = block(x, hubs, live, bias, past)
            if cache is not None:
                cache[i] = kv
        x = self.norm(x)
        split = 1 + present.size(2)
        return dict(world=x[:, :, 0], state=x[:, :, 1:split], entities=x[:, :, split:])

    def sample(self, hidden, records, noise, steps):
        result = {}
        for key, head in self.flows.items():
            live = records["present" if key == "state" else "entity_exists"]
            if noise[key].shape != records[key].shape or steps < 1:
                raise ValueError(
                    "Expected one noise vector per record and positive flow steps"
                )
            delta = head.sample(hidden[key], noise[key], steps)
            result[key] = (records[key] + delta).masked_fill(~live[..., None], 0)
        return result

    def loss(self, hidden, records, targets, valid):
        losses = {}
        for key, head in self.flows.items():
            flag = "present" if key == "state" else "entity_exists"
            mask = valid[..., None] & records[flag] & targets[flag]
            losses[key] = head.loss(hidden[key], targets[key] - records[key], mask)
        return losses


class TransitionOutcomes(nn.Module):
    """Separate reward and match-termination heads, conditioned on the sampled transition."""

    def __init__(self, config: JointConfig, *, reward=None, termination=None):
        super().__init__()
        self.twohot = SymexpTwohot()
        d = config.dim
        self.change = nn.Linear(config.state_dim, d)
        if config.entity_dim:
            self.entity_change = nn.Linear(config.entity_dim, d)
        self.reward = reward if reward is not None else nn.Linear(d, self.twohot.n_bins)
        self.termination = termination if termination is not None else nn.Linear(d, 1)

    def forward(self, hidden, before, after):
        def changes(key, layer, flag):
            live = before[flag] & after[flag]
            diff = (after[key] - before[key]).masked_fill(~live[..., None], 0)
            x = layer(symlog(diff)).masked_fill(~live[..., None], 0)
            return x, x.sum(-2) / live.sum(-1, keepdim=True).clamp_min(1)

        change, pooled = changes("state", self.change, "present")
        world = hidden["world"] + pooled
        if hasattr(self, "entity_change"):
            _, items = changes("entities", self.entity_change, "entity_exists")
            world = world + items
        players = hidden["state"] + change + world.unsqueeze(-2)
        return self.reward(players), self.termination(world).squeeze(-1)

    def predict(self, hidden, before, after):
        reward, end = self(hidden, before, after)
        return self.twohot.decode(reward).masked_fill(
            ~before["present"], 0
        ), end.sigmoid()

    def loss(self, hidden, before, after, batch, valid):
        reward, end = self(hidden, before, after)
        losses = {}
        if "reward" in batch:
            mask = (
                valid[..., None] & before["present"] & batch.get("reward_known", True)
            )
            labels = batch["reward"].masked_fill(~mask, 0)
            losses["reward"] = self.twohot.cross_entropy(reward, labels, mask)
        if "terminated" in batch:
            mask = valid & batch.get("end_known", True)
            labels = batch["terminated"].float().masked_fill(~mask, 0)
            losses["termination"] = _mean(
                F.binary_cross_entropy_with_logits(end, labels, reduction="none"), mask
            )
        return losses
