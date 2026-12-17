"""One causal transition per match, independent of how many cameras are decoded."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from vidyagym.data.joint import JointWindows
from vidyagym.train.wm.core import WorldStep
from vidyagym.train.wm.image import ImageWorldModel
from vidyagym.train.wm.reward import SymexpTwohot, symlog
from vidyagym.train.wm.views import JointViews


# Both sizes use the same latent geometry, history, hub count and prediction heads.
JOINT_RGB_PRESETS = {
    "baseline": dict(dim=96, heads=4, layers=2),
    "30m": dict(dim=512, heads=8, layers=3),
}


class JointConfig(PretrainedConfig):
    model_type = "vidyagym_joint"
    temporal_chunk = 1
    outcomes_validated = False

    def __init__(
        self,
        *,
        dim=128,
        layers=2,
        heads=4,
        hubs=4,
        context=16,
        agent_ids=("agent_0",),
        disc_heads=(),
        disc_names=(),
        cont_names=(),
        video_fps=8.0,
        frame_hw=(96, 192),
        view_owners=None,
        state_dim=0,
        entity_dim=0,
        outcome_mode="learned",
        pickup=False,
        codec_config=None,
        codec_id="",
        schema_digest=None,
        communication="hub",
        rollout_steps=1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if (
            min(dim, heads, layers, hubs, context, video_fps, rollout_steps) <= 0
            or not math.isfinite(video_fps)
            or dim % heads
        ):
            raise ValueError(
                "Expected positive model dimensions and frequency, dim divisible by heads"
            )
        if not agent_ids or len(set(agent_ids)) != len(agent_ids):
            raise ValueError("Expected distinct agent IDs")
        if len(disc_names) != len(disc_heads) or any(h < 2 for h in disc_heads):
            raise ValueError(
                "Each discrete action needs a name and at least two classes"
            )
        if communication not in ("hub", "dense", "isolated"):
            raise ValueError("Unknown communication mode")
        if outcome_mode not in ("learned", "pickup", "none"):
            raise ValueError("Expected learned, pickup or none outcomes")
        self.outcomes_validated = False
        self.dim, self.layers, self.heads, self.hubs, self.context = (
            dim,
            layers,
            heads,
            hubs,
            context,
        )
        self.agent_ids = list(agent_ids)
        self.disc_names, self.disc_heads, self.cont_names = (
            list(disc_names),
            list(disc_heads),
            list(cont_names),
        )
        self.frame_hw, self.video_fps = list(frame_hw), float(video_fps)
        self.view_owners = (
            list(range(len(agent_ids))) if view_owners is None else list(view_owners)
        )
        if any(not 0 <= i < len(agent_ids) for i in self.view_owners):
            raise ValueError("Invalid camera owner")
        if min(state_dim, entity_dim) < 0 or not (state_dim or self.view_owners):
            raise ValueError("Provide agent state or at least one view")
        self.state_dim, self.entity_dim = state_dim, entity_dim
        self.outcome_mode, self.pickup = (
            outcome_mode,
            pickup or outcome_mode == "pickup",
        )
        if self.pickup and (
            state_dim != 4
            or entity_dim != 3
            or self.disc_heads != [5, 2]
            or self.disc_names != ["move", "take"]
            or self.cont_names
            or self.view_owners
        ):
            raise ValueError(
                "pickup/v1 requires runner and item records, move/take and no cameras"
            )
        self.codec_config, self.codec_id = codec_config, codec_id
        self.schema_digest = schema_digest
        self.communication = communication
        self.rollout_steps = rollout_steps

    @property
    def n_agents(self):
        return len(self.agent_ids)

    @property
    def cont_dim(self):
        return len(self.cont_names)

    @property
    def codec_type(self):
        return "taesd" if self.view_owners else "state_only"

    @property
    def predict_outcomes(self):
        return self.outcome_mode != "none"


@dataclass(frozen=True)
class JointMemory:
    clock: Tensor
    present: Tensor
    z: Tensor | None = None
    state: Tensor | None = None
    entities: Tensor | None = None
    entity_exists: Tensor | None = None
    # Keys and values are [B,R,heads,W,head_dim]; times and validity [B,W].
    kv: tuple = ()
    times: Tensor | None = None
    valid: Tensor | None = None

    def reset_where(self, done_mask, fresh):
        """Replace finished rows from a new seed without touching live siblings."""
        if fresh.kv:
            raise ValueError("Partial reset requires a fresh single-boundary seed")

        def replace(x, y=None):
            if x is None:
                return None
            mask = done_mask.to(x.device).view(-1, *([1] * (x.ndim - 1)))
            return torch.where(mask, torch.zeros_like(x) if y is None else y, x)

        values = {
            f.name: replace(getattr(self, f.name), getattr(fresh, f.name))
            for f in fields(self)
            if f.name != "kv"
        }
        return JointMemory(
            **values, kv=tuple((replace(k), replace(v)) for k, v in self.kv)
        )


@dataclass
class JointStep(WorldStep):
    claim: Tensor | None = None
    agent_done: Tensor | None = None


def _ffn(d):
    return nn.Sequential(
        nn.LayerNorm(d),
        nn.Linear(d, 4 * d, bias=False),
        nn.GELU(),
        nn.Linear(4 * d, d, bias=False),
    )


class _Block(nn.Module):
    """Local history, then simultaneous cross-record messages within each tick."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.heads, self.keep, self.mode = cfg.heads, cfg.context - 1, cfg.communication
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        if self.mode != "isolated":
            self.read = nn.MultiheadAttention(
                d, cfg.heads, batch_first=True, bias=False
            )
        if self.mode == "hub":
            self.hub_norm = nn.LayerNorm(d)
            self.write = nn.MultiheadAttention(
                d, cfg.heads, batch_first=True, bias=False
            )
            self.hub_ffn = _ffn(d)
        self.ffn = _ffn(d)

    def forward(self, x, hubs, live, bias, past):
        b, t, r, d = x.shape
        q, k, v = (
            self.qkv(x)
            .view(b, t, r, 3, self.heads, -1)
            .permute(3, 0, 2, 4, 1, 5)
            .unbind()
        )
        if past is not None:
            k, v = torch.cat((past[0], k), -2), torch.cat((past[1], v), -2)
        # Flatten batch and record axes for portable four-dimensional SDPA.
        attn = F.scaled_dot_product_attention(
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            attn_mask=bias.repeat_interleave(r, dim=0),
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, r, t, d).transpose(1, 2))
        x = x.flatten(0, 1)
        local = self.norm(x)
        if self.mode == "hub":
            hubs = (
                hubs
                + self.write(
                    self.hub_norm(hubs),
                    local,
                    local,
                    key_padding_mask=~live.flatten(0, 1),
                    need_weights=False,
                )[0]
            )
            hubs = hubs + self.hub_ffn(hubs)
            messages = self.hub_norm(hubs)
            x = x + self.read(local, messages, messages, need_weights=False)[0]
        elif self.mode == "dense":
            x = (
                x
                + self.read(
                    local,
                    local,
                    local,
                    key_padding_mask=~live.flatten(0, 1),
                    need_weights=False,
                )[0]
            )
        x = (x + self.ffn(x)).view(b, t, r, d).masked_fill(~live[..., None], 0)
        cache = tuple(
            a[..., a.size(-2) - self.keep :, :].contiguous()
            if a.size(-2) >= self.keep
            else a
            for a in (k, v)
        )
        return x, hubs, cache


def _mean(error, mask):
    """Average only labeled elements, then average matches with labels."""
    error, mask = error.flatten(1), mask.flatten(1)
    counts = mask.sum(1)
    per_match = error.masked_fill(~mask, 0).sum(1) / counts.clamp_min(1)
    return per_match.sum() / (counts > 0).sum().clamp_min(1)


def joint_controls(disc, cont, eligible, heads):
    """Shared action representation for deterministic and flow transitions."""
    disc = disc.masked_fill(~eligible[..., None], 0)
    cont = cont.masked_fill(~eligible[..., None], 0)
    if heads and len(set(heads)) == 1:
        controls = [F.one_hot(disc.long(), heads[0]).flatten(-2).float()]
    else:
        controls = [
            F.one_hot(disc[..., i].long(), n).float() for i, n in enumerate(heads)
        ]
    return torch.cat(
        [*controls, symlog(cont.float()), eligible.float()[..., None]], -1
    )


class JointWorldModel(ImageWorldModel):
    config_class = JointConfig
    supports_state = True

    def __init__(self, config, codec=None):
        super().__init__(config, codec)
        c, d = config, config.dim
        self.world = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)
        self.hubs = nn.Parameter(torch.randn(1, c.hubs, d) * 0.02)
        self.time = nn.Linear(1, d)
        self.action = nn.Linear(sum(c.disc_heads) + c.cont_dim + 1, d)
        self.blocks = nn.ModuleList(_Block(c) for _ in range(c.layers))
        self.final = nn.LayerNorm(d)
        if c.state_dim:
            self.agent_in = nn.Linear(c.state_dim, d)
            self.agent_delta = nn.Linear(d, c.state_dim)
        if c.entity_dim:
            self.entity_in = nn.Linear(c.entity_dim, d)
            self.entity_delta = nn.Linear(d, c.entity_dim)
        if c.view_owners:
            self.views = JointViews(frame_hw=tuple(c.frame_hw), dim=d, heads=c.heads)
            self.visual_context = nn.Linear(2 * d, d)
        if c.pickup:
            # Relative position is observable. The network learns how controls,
            # reachability and rank affect the single categorical winner.
            self.claim_score = nn.Sequential(
                nn.Linear(2 * d + 3 + sum(c.disc_heads), d), nn.GELU(), nn.Linear(d, 1)
            )
            self.no_claim = nn.Linear(d, 1)
        if c.outcome_mode == "learned":
            self.twohot = SymexpTwohot()
            self.reward = nn.Linear(d + 1, 255)
            self.end = nn.Linear(d + 1, 1)
            self.agent_end = nn.Linear(d, 1)
        self.post_init()
        if c.view_owners:
            nn.init.normal_(self.views.delta.weight, std=0.01 / d**0.5)

    @classmethod
    def from_dataset(cls, dataset, codec=None, *, condition_state=False, **options):
        info = dataset.info
        ids = info.get("agent_ids") or dataset.episodes[0]["agent_ids"]
        state_dim = 0
        if condition_state or codec is None:
            if "agent_state_dim" not in info and info.get("state_dim", 0) % len(ids):
                raise ValueError(
                    "State must split into equal-width per-agent observations"
                )
            state_dim = info.get(
                "agent_state_dim", info.get("state_dim", 0) // len(ids)
            )
            if not state_dim or not info.get("has_state"):
                raise ValueError("Expected recorded agent observations")
        cfg = JointConfig(
            agent_ids=ids,
            disc_heads=info["disc_heads"],
            disc_names=info["disc_names"],
            cont_names=info["cont_names"],
            state_dim=state_dim,
            entity_dim=info.get("entity_dim", 0) if state_dim else 0,
            view_owners=info.get("view_owners") if codec is not None else [],
            frame_hw=codec.frame_hw if codec is not None else (),
            video_fps=options.pop(
                "video_fps", info.get("measured_fps") or info.get("video_fps") or 8.0
            ),
            schema_digest=info.get("schema_digest"),
            **options,
        )
        return cls(cfg, codec)

    def windows(self, dataset, *, cache=None, splits=("train", "val"), length=16):
        if self.config.schema_digest != dataset.info.get("schema_digest"):
            raise ValueError("Dataset schema differs from checkpoint")
        return tuple(
            JointWindows(dataset, cache, self.config, split=s, length=length)
            for s in splits
        )

    def as_env(self, seed_clips, *, preview=False, **options):
        from vidyagym.train.wm.env import JointPreviewEnv

        if not preview:
            raise ValueError(
                "Joint checkpoints are not qualified for RL; use preview=True"
            )
        return JointPreviewEnv(self, seed_clips, **options)

    def _transition(self, inputs, memory=None):
        """Only current records and outgoing controls are accepted here, never labels."""
        c = self.config
        dt, disc, cont = inputs["dt"].float(), inputs["disc"], inputs["cont"]
        b, t, a = disc.shape[:3]
        present = inputs.get(
            "present", torch.ones(b, t, a, dtype=torch.bool, device=dt.device)
        )
        eligible = inputs.get("eligible", present) & present
        action = joint_controls(disc, cont, eligible, c.disc_heads)
        time = self.time((dt * c.video_fps).clamp_min(1e-5).log()[..., None]).unsqueeze(
            2
        )
        players = self.action(action)
        if c.state_dim:
            state = inputs["state"].masked_fill(~present[..., None], 0).float()
            players = players + self.agent_in(symlog(state))
        if c.view_owners:
            owners = torch.tensor(c.view_owners, device=dt.device)
            known = inputs.get("view_known", present.index_select(2, owners))
            known = known & present.index_select(2, owners)
            z = inputs["z"].float().masked_fill(~known[..., None, None], 0)
            players = players + self.views.encode(z, owners, known, a)
        records = [self.world.expand(b, t, -1, -1), players]
        masks = [torch.ones_like(present[:, :, :1]), present]
        if c.entity_dim:
            entities = inputs["entities"].float()
            exists = inputs.get(
                "entity_exists", torch.ones_like(entities[..., 0], dtype=torch.bool)
            )
            entities = entities.masked_fill(~exists[..., None], 0)
            records.append(self.entity_in(symlog(entities)))
            masks.append(exists)
        live = torch.cat(masks, 2)
        x = (torch.cat(records, 2) + time).masked_fill(~live[..., None], 0)
        hubs = self.hubs.expand(b * t, -1, -1)
        times = dt.cumsum(1)
        valid = torch.ones_like(dt, dtype=torch.bool)
        if memory is not None:
            times = times + memory.clock[:, None]
            if memory.kv:
                times = torch.cat([memory.times, times], 1)
                valid = torch.cat([memory.valid, valid], 1)
        pos = torch.arange(times.size(1), device=dt.device)
        lag = pos[-t:, None] - pos[None, :]
        seconds = times[:, -t:, None] - times[:, None, :]
        slopes = torch.logspace(-2, 0, c.heads, device=dt.device)
        bias = -seconds[:, None] * c.video_fps * slopes[None, :, None, None]
        bias = bias.masked_fill(
            (lag < 0) | (lag >= c.context) | ~valid[:, None, None, :], -torch.inf
        )
        caches = []
        for i, block in enumerate(self.blocks):
            past = memory.kv[i] if memory is not None and memory.kv else None
            x, hubs, cache = block(x, hubs, live, bias, past)
            caches.append(cache)
        x = self.final(x)
        world, agent = x[:, :, 0], x[:, :, 1 : 1 + a]
        out = {}
        if c.state_dim:
            out["state"] = state + self.agent_delta(agent)
        if c.entity_dim:
            item = x[:, :, 1 + a :]
            out["entities"] = entities + self.entity_delta(item)
        won = torch.zeros_like(present)
        if c.pickup:
            if entities.size(2) != 1:
                raise ValueError("pickup/v1 has exactly one item")
            relation = torch.cat(
                [state[..., :2] - entities[..., :2], state[..., 2:3]], -1
            )
            pair = torch.cat(
                [agent, item.expand_as(agent), relation, action[..., :-1]], -1
            )
            scores = self.claim_score(pair).squeeze(-1)
            allowed = eligible & exists & (entities[..., 2] > 0.5)
            scores = scores.masked_fill(~allowed, -torch.inf)
            logits = torch.cat([self.no_claim(item).squeeze(-1), scores], -1)
            # A tie is a no-claim rather than an arbitrary storage-order win.
            best = logits.amax(-1, keepdim=True)
            winner = logits.argmax(-1, keepdim=True).masked_fill(
                (logits == best).sum(-1, keepdim=True) > 1, 0
            )
            won = winner == torch.arange(1, a + 1, device=dt.device)
            out.update(claim_logits=logits, claim=winner)
            inventory = torch.maximum(state[..., 3], won.float())
            out["state"] = torch.cat(
                [
                    out["state"][..., :2].clamp(0, 4),
                    state[..., 2:3],
                    inventory[..., None],
                ],
                -1,
            )
            available = entities[..., 2] * (winner == 0)
            out["entities"] = torch.cat([entities[..., :2], available[..., None]], -1)
        if c.outcome_mode == "learned":
            out["reward_logits"] = self.reward(
                torch.cat([agent, won.float()[..., None]], -1)
            )
            out["end_logits"] = self.end(
                torch.cat([world, won.any(-1, keepdim=True).float()], -1)
            ).squeeze(-1)
            out["agent_logits"] = self.agent_end(agent).squeeze(-1)
        elif c.outcome_mode == "pickup":
            out["reward"], out["done"] = won.float(), won.any(-1).float()
        if c.view_owners:
            owner = agent.index_select(2, owners)
            context = self.visual_context(
                torch.cat([owner, world.unsqueeze(2).expand_as(owner)], -1)
            )
            out["z"] = self.views.predict(z, context).masked_fill(
                ~known[..., None, None], 0
            )
        if c.state_dim:
            out["state"] = out["state"].masked_fill(~present[..., None], 0)
        if c.entity_dim:
            out["entities"] = out["entities"].masked_fill(~exists[..., None], 0)
        start = max(0, times.size(1) - c.context + 1)
        nxt = JointMemory(
            clock=times[:, -1],
            present=present[:, -1],
            kv=tuple(caches),
            times=times[:, start:],
            valid=valid[:, start:],
            state=out["state"][:, -1] if c.state_dim else None,
            entities=out["entities"][:, -1] if c.entity_dim else None,
            entity_exists=exists[:, -1] if c.entity_dim else None,
            z=out["z"][:, -1] if c.view_owners else None,
        )
        return out, nxt

    def _loss(self, batch, out):
        valid = batch.get("valid", torch.ones_like(batch["dt"], dtype=torch.bool))

        def mask(key, default):
            return batch[key] if key in batch else default

        losses = {}
        counts = {}

        def record(name, err, selected):
            counts[name] = selected.sum()
            losses[name] = _mean(err, selected)

        for key, flag in (
            ("state", "present"),
            ("entities", "entity_exists"),
            ("z", "view_known"),
        ):
            if key not in out:
                continue
            selected = valid[..., None].expand_as(
                out[key][..., 0] if key != "z" else out[key][..., 0, 0]
            )
            if flag in batch:
                selected = selected & batch[flag][:, :-1] & batch[flag][:, 1:]
            target = batch[key][:, 1:].float()
            if key == "z":
                delta = (out[key] - target).masked_fill(~selected[..., None, None], 0)
                err = delta.square().mean((-1, -2))
            else:
                delta = (out[key] - target).masked_fill(~selected[..., None], 0)
                err = F.smooth_l1_loss(
                    delta, torch.zeros_like(delta), reduction="none"
                ).mean(-1)
            record(key + "_loss", err, selected)
        if "claim_logits" in out:
            use = valid[..., None] & mask("claim_known", True)
            target = batch["claim_target"].masked_fill(~use, 0)
            err = -out["claim_logits"].log_softmax(-1).gather(-1, target)
            record("claim_ce", err, use)
        if "reward_logits" in out:
            use = valid[..., None].expand_as(batch["reward"]) & mask(
                "reward_known", True
            )
            if "present" in batch:
                use = use & batch["present"][:, :-1]
            labels = self.twohot.encode(batch["reward"].masked_fill(~use, 0))
            record(
                "reward_ce",
                -(labels * out["reward_logits"].log_softmax(-1)).sum(-1),
                use,
            )
            use = valid & mask("end_known", True)
            record(
                "end_bce",
                F.binary_cross_entropy_with_logits(
                    out["end_logits"], batch["terminated"].float(), reduction="none"
                ),
                use,
            )
            if "agent_end_known" in batch:
                record(
                    "agent_bce",
                    F.binary_cross_entropy_with_logits(
                        out["agent_logits"],
                        batch["agent_ended"].float(),
                        reduction="none",
                    ),
                    valid[..., None] & batch["agent_end_known"],
                )
        return losses, counts

    def training_step(self, batch):
        obs = ("state", "entities", "z", "present", "entity_exists", "view_known")
        controls = ("disc", "cont", "dt", "eligible")
        inputs = {k: batch[k][:, :-1] for k in obs if k in batch}
        inputs.update({k: batch[k] for k in controls if k in batch})
        pred, _ = self._transition(inputs)
        losses, counts = self._loss(batch, pred)
        if not sum(counts.values()):
            raise ValueError("No labeled targets in joint batch")
        total = self._objective(losses)
        length = batch["dt"].size(1)
        horizon = min(length, self.config.rollout_steps)
        if horizon > 1:
            # Parallel prefix plus a differentiable autoregressive suffix.
            start = length - horizon
            first, mem = self._transition(
                {k: v[:, : start + 1] for k, v in inputs.items()}
            )
            future = [{k: v[:, -1:] for k, v in first.items()}]
            for i in range(start + 1, length):
                u = {k: inputs[k][:, i : i + 1] for k in controls if k in inputs}
                out, mem = self._transition(self._with_memory(mem, u), mem)
                future.append(out)
            rollout = {k: torch.cat([row[k] for row in future], 1) for k in first}
            suffix, suffix_counts = self._loss(
                {k: v[:, start:] for k, v in batch.items()}, rollout
            )
            if sum(suffix_counts.values()):
                losses["unroll"] = self._objective(suffix)
                total = (total + losses["unroll"]) * 0.5
        losses.update({k + "_count": v for k, v in counts.items()})
        return total, {k: v.detach() for k, v in losses.items()}

    def _objective(self, losses):
        # Keep the initially large 255-bin cross entropy from dominating visual gradients.
        if self.config.view_owners:
            return sum(
                v * (0.05 if k in ("reward_ce", "end_bce", "agent_bce") else 1.0)
                for k, v in losses.items()
            )
        return sum(losses.values())

    @staticmethod
    def _with_memory(mem, u):
        for k in ("z", "state", "entities", "present", "entity_exists"):
            value = getattr(mem, k)
            if value is not None:
                u[k] = value[:, None]
        return u

    @torch.no_grad()
    def init_memory(
        self,
        init_obs_or_z=None,
        *,
        init_state=None,
        entities=None,
        is_latent=False,
        present=None,
        entity_exists=None,
    ):
        c = self.config
        if (
            bool(c.view_owners) != (init_obs_or_z is not None)
            or bool(c.state_dim) != (init_state is not None)
            or bool(c.entity_dim) != (entities is not None)
        ):
            raise ValueError("Seed modalities must match the checkpoint")
        z = None
        if c.view_owners:
            z = init_obs_or_z.to(self.device).float()
            if z.ndim == (3 if is_latent else 4):
                z = z.unsqueeze(0)
            if not is_latent:
                if self.codec is None:
                    raise ValueError("RGB initialization requires a codec")
                z = self.codec.encode(z)
            if z.shape[1:] != (len(c.view_owners), *self.views.grid_shape):
                raise ValueError("Expected one grid per tracked view")
        b = z.size(0) if z is not None else init_state.size(0)
        if init_state is not None:
            if init_state.shape != (b, c.n_agents, c.state_dim):
                raise ValueError("Expected seed state [B,A,D]")
            init_state = init_state.to(self.device).float()
        if entities is not None:
            if (
                entities.ndim != 3
                or entities.size(0) != b
                or entities.size(2) != c.entity_dim
            ):
                raise ValueError("Expected seed entities [B,E,F]")
            entities = entities.to(self.device).float()
            entity_exists = (
                torch.ones_like(entities[..., 0], dtype=torch.bool)
                if entity_exists is None
                else entity_exists.to(self.device).bool()
            )
        active = (
            torch.ones(b, c.n_agents, dtype=torch.bool, device=self.device)
            if present is None
            else present.to(self.device).bool()
        )
        if active.shape != (b, c.n_agents):
            raise ValueError("Expected one presence mask per match and agent")
        if entities is not None and entity_exists.shape != entities.shape[:2]:
            raise ValueError("Expected one presence mask per match and entity")
        return JointMemory(
            torch.zeros(b, device=self.device),
            active,
            z,
            init_state,
            entities,
            entity_exists,
        )

    @torch.no_grad()
    def step(
        self,
        mem,
        disc_action,
        cont_action,
        *,
        dt=None,
        eligible=None,
        decode=True,
        render_agents=None,
        requested_views=None,
        state_only=False,
        steps=None,
        state_steps=None,
        fixed_eps=None,
        game_id=None,
    ):
        c = self.config
        b, a = mem.present.shape
        if game_id is not None or (state_only and c.view_owners):
            raise ValueError("Unsupported game or mode")
        dt = (
            torch.as_tensor(1 / c.video_fps if dt is None else dt, device=self.device)
            .reshape(-1, 1)
            .expand(b, 1)
        )
        if not (torch.isfinite(dt) & (dt > 0)).all():
            raise ValueError("Expected positive elapsed seconds")
        for value, width in (
            (disc_action, len(c.disc_heads)),
            (cont_action, c.cont_dim),
        ):
            if value.shape not in ((b, a, width), (b, a, 1, width)):
                raise ValueError("Expected one action per match and agent")
        u = dict(
            dt=dt,
            disc=disc_action.to(self.device).reshape(b, 1, a, len(c.disc_heads)),
            cont=cont_action.to(self.device).reshape(b, 1, a, c.cont_dim),
        )
        if eligible is not None:
            u["eligible"] = eligible.to(self.device).bool().reshape(b, 1, a)
        raw, nxt = self._transition(self._with_memory(mem, u), mem)
        out = JointStep(
            z_next=nxt.z, state=raw.get("state"), claim=raw.get("claim", None)
        )
        if out.claim is not None:
            out.claim = out.claim[:, 0]
        if "reward_logits" in raw:
            out.reward = self.twohot.decode(raw["reward_logits"]).transpose(1, 2)
            out.done = raw["end_logits"].sigmoid()
            if getattr(c, "has_agent_end_labels", False):
                out.agent_done = raw["agent_logits"].sigmoid().transpose(1, 2)
        elif "reward" in raw:
            out.reward, out.done = raw["reward"].transpose(1, 2), raw["done"]
        if out.reward is not None:
            out.reward = out.reward.masked_fill(~mem.present[..., None], 0)
        if decode and nxt.z is not None:
            selected = requested_views
            if selected is None:
                selected = [
                    i
                    for i, owner in enumerate(c.view_owners)
                    if render_agents is None or owner in render_agents
                ]
            if len(selected):
                if len(set(selected)) != len(selected) or any(
                    i < 0 or i >= len(c.view_owners) for i in selected
                ):
                    raise ValueError("Expected unique tracked view indices")
                if self.codec is None:
                    raise ValueError("RGB decoding requires a codec")
                out.frames = self.codec.decode(nxt.z[:, list(selected)]).unsqueeze(2)
        return out, nxt
