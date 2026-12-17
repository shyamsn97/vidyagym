"""Single-view causal prediction. Each input (z[t], action[t]) predicts z[t+1]."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PretrainedConfig

from vidyagym.train.wm.codecs import ImageCodec
from vidyagym.train.wm.core import WorldMemory, WorldStep
from vidyagym.train.wm.image import ImageWorldModel


class PredictorConfig(PretrainedConfig):
    model_type = "vidyagym_visual_predictor"
    temporal_chunk = 1
    codec_type = "taesd"
    n_agents = 1
    state_dim = 0

    def __init__(
        self,
        *,
        dim=512,
        layers=8,
        heads=8,
        context=16,
        frame_hw=(256, 512),
        disc_heads=(),
        disc_names=(),
        cont_names=(),
        agent_ids=("agent_0",),
        video_fps=8.0,
        codec_config=None,
        codec_id="",
        motion_px=None,
        motion_lag=0,
        hard_transport=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dim, self.layers, self.heads, self.context = dim, layers, heads, context
        self.frame_hw, self.agent_ids = list(frame_hw), list(agent_ids)
        self.disc_heads, self.disc_names = list(disc_heads), list(disc_names)
        self.cont_names = list(cont_names)
        self.video_fps = float(video_fps)
        self.codec_config, self.codec_id = codec_config, codec_id
        # Optional screen displacement (x, y) per unit of a named continuous action.
        self.motion_px = dict(motion_px or {})
        self.motion_lag = motion_lag
        self.hard_transport = hard_transport
        if motion_lag not in (0, 1, 2) or any(
            k not in cont_names or len(v) != 2 for k, v in self.motion_px.items()
        ):
            raise ValueError("Expected named 2D motion coefficients and lag 0, 1 or 2")
        if min(dim, layers, heads, context, video_fps) <= 0 or dim % heads:
            raise ValueError("Expected positive sizes, FPS and dim divisible by heads")
        if (
            len(agent_ids) != 1
            or len(frame_hw) != 2
            or any(v <= 0 or v % 32 for v in frame_hw)
        ):
            raise ValueError("Expected one agent and frame dimensions divisible by 32")
        if len(disc_names) != len(disc_heads) or any(n != 2 for n in disc_heads):
            raise ValueError("This predictor requires named binary buttons")

    @property
    def cont_dim(self):
        return len(self.cont_names)


class _Block(nn.Module):
    """Spatial attention within a frame, temporal attention at each patch."""

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.spatial_norm = nn.LayerNorm(d)
        self.temporal_norm = nn.LayerNorm(d)
        self.spatial = nn.Linear(d, 3 * d)
        self.temporal = nn.Linear(d, 3 * d)
        self.spatial_out = nn.Linear(d, d)
        self.temporal_out = nn.Linear(d, d)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    def _qkv(self, x):
        b, t, d3 = x.shape
        return (
            x.reshape(b, t, 3, self.heads, d3 // (3 * self.heads))
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

    def forward(self, x, scale, shift, mask, past, keep):
        b, t, s, d = x.shape
        spatial = self.spatial_norm(x) * (1 + scale) + shift
        q, k, v = self._qkv(self.spatial(spatial.flatten(0, 1)))
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.spatial_out(y.transpose(1, 2).reshape(b, t, s, d))

        temporal = self.temporal_norm(x).transpose(1, 2).reshape(b * s, t, d)
        q, k, v = self._qkv(self.temporal(temporal))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.temporal_out(y.transpose(1, 2).reshape(b, s, t, d).transpose(1, 2))
        cache = (k[:, :, -keep:], v[:, :, -keep:]) if keep else None
        return x + self.mlp(x), cache


class VisualWorldModel(ImageWorldModel):
    """Deterministic next-latent MSE baseline. No reward, state or diffusion heads."""

    config_class = PredictorConfig

    def __init__(self, config: PredictorConfig, codec: ImageCodec | None = None):
        super().__init__(config, codec)
        d = config.dim
        n_patches = (config.frame_hw[0] // 32) * (config.frame_hw[1] // 32)
        self.position = nn.Parameter(torch.randn(1, 1, n_patches, d) * 0.02)
        self.embed = nn.Linear(ImageCodec.latent_channels, d)
        # Keep three ordered ticks to expose short input delays without shifting targets.
        n_inputs = len(config.disc_heads) + config.cont_dim + 1
        self.control = nn.Sequential(
            nn.Linear(3 * n_inputs, d), nn.SiLU(), nn.Linear(d, 2 * d)
        )
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        # Optional 4x4 mask per token: stationary content (e.g. HUD) vs moving image.
        channels = ImageCodec.latent_channels
        if config.motion_px:
            channels += ImageCodec.patch_size**2
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, channels))
        self.post_init()

    def forward(self, z: Tensor, disc: Tensor, cont: Tensor, dt: Tensor, memory=None):
        """Batched causal training and streaming share the same attention and controls.

        z: [B,T,S,D], disc/cont: [B,T,K/C], dt: [B,T] seconds. No future shift.
        """
        b, t = z.shape[:2]
        if (
            z.ndim != 4
            or not t
            or disc.shape != (b, t, len(self.config.disc_heads))
            or (cont.shape != (b, t, self.config.cont_dim) or dt.shape != (b, t))
        ):
            raise ValueError(
                "Expected one outgoing action and duration per input frame"
            )
        duration = torch.log((dt.float() * self.config.video_fps).clamp_min(1e-4))
        a = torch.cat(
            [disc.float(), cont.sign() * torch.log1p(cont.abs()), duration[..., None]],
            dim=-1,
        )
        past = [None] * len(self.blocks) if memory is None else memory["kv"]
        history = (
            a.new_zeros(b, 2, a.size(-1)) if memory is None else memory["actions"][0]
        )
        a = torch.cat([history, a], dim=1)
        ordered = torch.cat([a[:, i : i + t] for i in range(3)], dim=-1)
        scale, shift = self.control(ordered).unsqueeze(2).chunk(2, dim=-1)

        # Head-specific recency bias, measured relative to the end of the KV cache.
        prev = 0 if past[0] is None else past[0][0].size(2)
        idx = torch.arange(t + prev, device=z.device)
        age = idx[prev:, None] - idx[None, :]
        slopes = torch.logspace(-2, 0, self.config.heads, device=z.device)
        mask = (-slopes[:, None, None] * age).masked_fill(
            (age < 0) | (age >= self.config.context), -torch.inf
        )
        x = self.embed(z.float()) + self.position
        kv = []
        for block, cached in zip(self.blocks, past, strict=True):
            x, updated = block(x, scale, shift, mask, cached, self.config.context - 1)
            kv.append(updated)
        pred = self.readout(x).float()
        if self.config.motion_px:
            start = 2 - self.config.motion_lag
            controls = a[:, start : start + t, len(self.config.disc_names) : -1]
            raw = controls.sign() * torch.expm1(controls.abs())
            pred = self._transport(z.float(), pred, raw)
        return pred, {"kv": kv, "actions": [a[:, -2:]]}

    def _transport(self, z, pred, controls):
        """Warp unpacked TAESD cells, then learn what to keep and what to change."""
        b, t, s, d = z.shape
        h, w = self.config.frame_hw
        patch = ImageCodec.patch_size
        cells = z.flatten(0, 1).transpose(1, 2).reshape(b * t, d, h // 32, w // 32)
        cells = F.pixel_shuffle(cells, patch)
        dx = dy = 0
        for key, (sx, sy) in self.config.motion_px.items():
            value = controls[..., self.config.cont_names.index(key)].reshape(-1, 1, 1)
            dx = dx + value * (2 * sx / w)
            dy = dy + value * (2 * sy / h)
        # Backward sampling: positive image displacement reads from the left/top.
        x = (torch.arange(cells.size(3), device=z.device) + 0.5) * (
            2 / cells.size(3)
        ) - 1
        y = (torch.arange(cells.size(2), device=z.device) + 0.5) * (
            2 / cells.size(2)
        ) - 1
        grid = torch.stack(torch.broadcast_tensors(x - dx, y[:, None] - dy), dim=-1)
        # Inference ablation: avoid repeatedly interpolating the same fine detail.
        hard = self.config.hard_transport and not self.training
        moved = F.grid_sample(
            cells,
            grid,
            mode="nearest" if hard else "bilinear",
            padding_mode="border",
            align_corners=False,
        )
        moved = (
            F.pixel_unshuffle(moved, patch)
            .flatten(2)
            .transpose(1, 2)
            .reshape(b, t, s, d)
        )
        delta, mask = pred.split([d, patch**2], dim=-1)
        blend = (mask > 0).float() if hard else mask.sigmoid()
        blend = blend.repeat(1, 1, 1, d // patch**2)
        return torch.lerp(z, moved, blend) + 0.15 * delta.tanh()

    def training_step(self, batch, *, input_noise=0.0, rollout_steps=1):
        """Train on real prefixes, then feed back predictions without detaching.

        The last rollout_steps targets form the simulation. Its first prediction
        comes from the parallel prefix pass. Later inputs never use target frames.
        Keep a one-step prefix loss so longer horizons don't erase that signal.
        """
        z = batch["z"].float()
        if not 1 <= rollout_steps < z.size(1):
            raise ValueError("Need at least one real frame and one rollout target")
        prefix = z.size(1) - rollout_steps
        inputs = z[:, :prefix]
        if input_noise:
            inputs = inputs + input_noise * torch.randn_like(inputs)
        disc, cont, dt = batch["disc"], batch["cont"], batch["dt"]
        if rollout_steps > 1:
            dt = dt.clone()
            dt[:, prefix - 1 :] = 1 / self.config.video_fps
        pred, cache = self(inputs, disc[:, :prefix], cont[:, :prefix], dt[:, :prefix])
        one = F.mse_loss(pred, z[:, 1 : prefix + 1])
        if rollout_steps == 1:
            return one, {"mse": one.detach()}

        future = [pred[:, -1:]]
        for t in range(prefix, z.size(1) - 1):
            pred, cache = self(
                future[-1],
                disc[:, t : t + 1],
                cont[:, t : t + 1],
                dt[:, t : t + 1],
                cache,
            )
            future.append(pred)
        multi = F.mse_loss(torch.cat(future, dim=1), z[:, prefix:])
        return (one + multi) / 2, {"mse": one.detach(), "rollout_mse": multi.detach()}

    @torch.no_grad()
    def init_memory(
        self,
        init_obs_or_z,
        *,
        init_state=None,
        is_latent=False,
        prefix_disc=None,
        prefix_cont=None,
        prefix_dt=None,
    ):
        """Prefill T-1 transitions and reserve the final observed frame for the first step."""
        if init_state is not None:
            raise ValueError("VisualWorldModel does not consume privileged state")
        if not is_latent and self.codec is None:
            raise ValueError("RGB initialization requires an image codec")
        x = init_obs_or_z.to(self.position.device)
        if x.ndim == (3 if is_latent else 4):
            x = x.unsqueeze(0)
        z = x if is_latent else self.codec.encode(x)
        if z.ndim != 4 or not z.shape[1]:
            raise ValueError("Expected at least one prefix frame")
        cache = None
        if z.shape[1] > 1:
            if prefix_disc is None or prefix_cont is None or prefix_dt is None:
                raise ValueError(
                    "A multi-frame prefix requires its T-1 actions and durations"
                )
            _, cache = self(
                z[:, :-1],
                prefix_disc.to(z.device),
                prefix_cont.to(z.device),
                prefix_dt.to(z.device),
            )
        return WorldMemory(z=z[:, -1:], pred_mem=cache)

    @torch.no_grad()
    def step(
        self,
        mem,
        disc_action,
        cont_action,
        *,
        dt=None,
        decode=True,
        state_only=False,
        render_agents: Sequence[int] | None = None,
        steps=None,
        state_steps=8,
        fixed_eps=None,
        game_id=None,
    ):
        if (
            state_only
            or game_id is not None
            or (render_agents is not None and list(render_agents) not in ([], [0]))
        ):
            raise ValueError("Only single-view RGB rollouts are supported")
        z = mem.z
        b = z.size(0)
        if dt is None:
            dt = 1 / self.config.video_fps
        if not isinstance(dt, Tensor):
            dt = torch.full((b, 1), float(dt), device=z.device)
        disc = disc_action.to(z.device).reshape(b, 1, len(self.config.disc_heads))
        cont = cont_action.to(z.device).reshape(b, 1, self.config.cont_dim)
        pred, cache = self(
            z, disc, cont, dt.to(z.device).reshape(-1, 1).expand(b, 1), mem.pred_mem
        )
        frames = None
        if decode and (render_agents is None or len(render_agents)):
            if self.codec is None:
                raise ValueError("RGB decoding requires an image codec")
            frames = self.codec.decode(pred).unsqueeze(1)
        return WorldStep(z_next=pred, frames=frames), WorldMemory(
            z=pred, pred_mem=cache
        )
