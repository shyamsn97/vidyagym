"""Single-frame WDDQ adaptation (Xiong et al., arXiv:2612.06312 §3.2).

Uses the VidyaGym TAESD grid, not the four-frame Minecraft autoencoder.
The temporal recurrence is written in PyTorch for portability. The optional
observation-state and outcome heads are VidyaGym extensions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from vidyagym.train.wm.codecs import ImageCodec
from vidyagym.train.wm.conditioning import ActionEncoder, RMSNorm, SinusoidalMLP
from vidyagym.train.wm.core import WorldMemory, WorldStep
from vidyagym.train.wm.image import ImageWorldModel
from vidyagym.train.wm.reward import RewardDoneHead, symexp, symlog


class WDDQConfig(PretrainedConfig):
    model_type = "vidyagym_wddq_image"
    temporal_chunk = 1
    n_agents = 1
    codec_type = "taesd"

    def __init__(
        self,
        *,
        dim=256,
        heads=8,
        layers=6,
        unmasked_layers=2,
        diffuser_layers=4,
        mask_ratio=0.5,
        action_tokens=4,
        frame_hw=(256, 512),
        video_fps=8.0,
        agent_ids=("agent_0",),
        disc_heads=(),
        disc_names=(),
        cont_names=(),
        state_dim=0,
        predict_outcomes=True,
        outcomes_validated=False,
        codec_id="",
        codec_config=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if (
            min(
                dim,
                heads,
                layers,
                unmasked_layers,
                diffuser_layers,
                action_tokens,
                video_fps,
            )
            <= 0
            or dim % heads
        ):
            raise ValueError(
                "Expected positive sizes and FPS, with dim divisible by heads"
            )
        if unmasked_layers >= layers or not 0 <= mask_ratio < 1:
            raise ValueError(
                "Need masked and unmasked predictor blocks and mask_ratio in [0,1)"
            )
        if (
            len(agent_ids) != 1
            or len(frame_hw) != 2
            or any(v <= 0 or v % 32 for v in frame_hw)
        ):
            raise ValueError("Expected one agent and frame dimensions divisible by 32")
        if (
            len(disc_names) != len(disc_heads)
            or any(n < 2 for n in disc_heads)
            or state_dim < 0
        ):
            raise ValueError("Invalid action or state schema")
        self.dim, self.heads, self.layers = dim, heads, layers
        self.unmasked_layers, self.diffuser_layers = unmasked_layers, diffuser_layers
        self.mask_ratio, self.action_tokens = mask_ratio, action_tokens
        self.frame_hw, self.video_fps = list(frame_hw), float(video_fps)
        self.agent_ids, self.disc_heads = list(agent_ids), list(disc_heads)
        self.disc_names, self.cont_names = list(disc_names), list(cont_names)
        self.state_dim, self.predict_outcomes = state_dim, predict_outcomes
        self.outcomes_validated = bool(outcomes_validated and predict_outcomes)
        self.codec_id, self.codec_config = codec_id, codec_config

    @property
    def cont_dim(self):
        return len(self.cont_names)


class _GatedDeltaNet(nn.Module):
    """Per-spatial-token causal delta-rule memory. No history grows with rollout length."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(3 * dim, 3 * dim, 4, groups=3 * dim, bias=False)
        self.gates = nn.Linear(dim, 2 * heads + dim)
        self.norm = RMSNorm(dim // heads)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, previous):
        b, t, s, d = x.shape
        h, k = self.heads, d // self.heads
        qkv = self.qkv(x).permute(0, 2, 3, 1)
        if previous is None:
            matrix = x.new_zeros(b, s, h, k, k, dtype=torch.float32)
            tail = qkv.new_zeros(b, s, 3 * d, 3)
        else:
            matrix, tail = previous
        joined = torch.cat([tail, qkv], dim=-1)
        mixed = self.conv(joined.flatten(0, 1)).transpose(1, 2)
        q, key, value = F.silu(mixed).reshape(b, s, t, 3, h, k).float().unbind(3)
        q, key = F.normalize(q, dim=-1), F.normalize(key, dim=-1)
        decay, beta, gate = self.gates(x).split((h, h, d), -1)
        decay = (decay.float() + 2).sigmoid()
        beta = beta.float().sigmoid()
        outputs = []
        for i in range(t):
            # Decay old associations, then write a fraction of the value residual.
            matrix = matrix * decay[:, i, :, :, None, None]
            key_i = key[:, :, i, :, :, None]
            residual = value[:, :, i] - (matrix * key_i).sum(-2)
            update = beta[:, i, :, :, None] * residual
            matrix = matrix + key_i * update.unsqueeze(-2)
            outputs.append((matrix * q[:, :, i, :, :, None]).sum(-2))
        read = self.norm(torch.stack(outputs, dim=1).to(x.dtype)).reshape_as(x)
        return self.out(read * F.silu(gate)), (matrix, joined[..., -3:].contiguous())


class _Block(nn.Module):
    """Adaptive RMS spatial attention and FFN; only the predictor mixes time."""

    def __init__(self, cfg, *, temporal):
        super().__init__()
        d = cfg.dim
        self.temporal = _GatedDeltaNet(d, cfg.heads) if temporal else None
        self.heads = cfg.heads
        self.modulate = nn.Linear(d, (3 if temporal else 2) * d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x, cond, previous=None):
        b, t, s, d = x.shape
        scales = self.modulate(cond).unsqueeze(2).split(d, -1)
        cache = None
        if self.temporal is not None:
            delta, cache = self.temporal(
                F.rms_norm(x, (d,)) * (1 + scales[2]), previous
            )
            x = x + delta
        y = F.rms_norm(x, (d,)) * (1 + scales[0])
        qkv = self.qkv(y).reshape(b * t, s, 3, self.heads, d // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + self.out(y)
        y = F.rms_norm(x, (d,)) * (1 + scales[1])
        return x + self.down(F.relu(self.up(y)).square()), cache


class _Condition(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.actions = ActionEncoder(
            disc_heads=cfg.disc_heads,
            cont_dim=cfg.cont_dim,
            dim=cfg.dim,
            temporal_chunk=1,
            n_action_tokens=cfg.action_tokens,
        )
        self.fps = cfg.video_fps
        self.context = nn.Linear(1 + cfg.state_dim, cfg.dim)

    def forward(self, disc, cont, dt, state):
        tokens, ada = self.actions(disc.unsqueeze(2), cont.unsqueeze(2))
        context = torch.log((dt.float() * self.fps).clamp_min(1e-6)).unsqueeze(-1)
        if state is not None:
            context = torch.cat([context, symlog(state.float())], dim=-1)
        return tokens.squeeze(2), ada.squeeze(2) + self.context(context)


class _Predictor(nn.Module):
    def __init__(self, cfg, tokens):
        super().__init__()
        self.condition = _Condition(cfg)
        self.embed = nn.Linear(ImageCodec.latent_channels, cfg.dim)
        self.position = nn.Parameter(torch.randn(1, 1, tokens, cfg.dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, cfg.dim))
        self.drop = min(tokens - 1, int((tokens + cfg.action_tokens) * cfg.mask_ratio))
        self.restore_at = cfg.layers - cfg.unmasked_layers
        self.blocks = nn.ModuleList(
            _Block(cfg, temporal=True) for _ in range(cfg.layers)
        )
        self.readout = nn.Sequential(
            RMSNorm(cfg.dim), nn.Linear(cfg.dim, ImageCodec.latent_channels)
        )

    def forward(self, z, controls, memory=None):
        b, t, s, _ = z.shape
        action, cond = self.condition(*controls)
        x = self.embed(z) + self.position
        indices = None
        if self.training and self.drop and memory is None:
            # A single tube mask per sequence. Dropped tokens consume no early-block compute.
            keep = torch.rand(b, s, device=x.device).argsort(dim=1)[:, self.drop :]
            indices = keep[:, None, :, None].expand(-1, t, -1, x.size(-1))
            x = x.gather(2, indices)
        x = torch.cat((x, action), dim=2)
        cache = {"matrix": [], "tail": []}
        for i, block in enumerate(self.blocks):
            if i == self.restore_at and indices is not None:
                count = indices.size(2)
                base = (self.mask_token + self.position).expand(b, t, -1, -1)
                x = torch.cat(
                    (base.scatter(2, indices, x[:, :, :count]), x[:, :, count:]), dim=2
                )
            previous = (
                None if memory is None else (memory["matrix"][i], memory["tail"][i])
            )
            x, (matrix, tail) = block(x, cond, previous)
            cache["matrix"].append(matrix)
            cache["tail"].append(tail)
        return self.readout(x[:, :, :s]), x.mean(dim=2), cache


class _SpatialFlow(nn.Module):
    """Independent per-frame rectified flow. No gradients into the predictor."""

    def __init__(self, cfg, tokens):
        super().__init__()
        self.condition = _Condition(cfg)
        self.noise = SinusoidalMLP(cfg.dim)
        self.embed = nn.Linear(2 * ImageCodec.latent_channels, cfg.dim)
        self.position = nn.Parameter(torch.randn(1, 1, tokens, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList(
            _Block(cfg, temporal=False) for _ in range(cfg.diffuser_layers)
        )
        self.readout = nn.Sequential(
            RMSNorm(cfg.dim), nn.Linear(cfg.dim, ImageCodec.latent_channels)
        )

    def forward(self, noisy, sigma, prediction, condition):
        action, ada = condition
        x = self.embed(torch.cat([noisy, prediction.detach()], -1)) + self.position
        x = torch.cat((x, action), dim=2)
        cond = ada + self.noise(sigma)
        for block in self.blocks:
            x, _ = block(x, cond)
        return self.readout(x[:, :, : noisy.size(2)])


class WDDQWorldModel(ImageWorldModel):
    config_class = WDDQConfig
    supports_state = True

    def __init__(self, config: WDDQConfig, codec: ImageCodec | None = None):
        super().__init__(config, codec)
        self.tokens = (config.frame_hw[0] // 32) * (config.frame_hw[1] // 32)
        self.predictor = _Predictor(config, self.tokens)
        self.diffuser = _SpatialFlow(config, self.tokens)
        self.outcomes = (
            RewardDoneHead(config.dim, temporal_chunk=1)
            if config.predict_outcomes
            else None
        )
        self.state_delta = (
            nn.Linear(config.dim, config.state_dim) if config.state_dim else None
        )
        self.post_init()

    def _check_state(self, state, shape):
        if self.config.state_dim:
            if state is None or state.shape != (*shape, self.config.state_dim):
                raise ValueError(
                    "Expected observation state matching the checkpoint schema"
                )
        elif state is not None:
            raise ValueError("Image-only checkpoint does not consume state")

    def training_step(self, batch):
        z = batch["z"].float()
        b, t = z.shape[:2]
        if (
            t < 2
            or z.shape[2:] != (self.tokens, ImageCodec.latent_channels)
            or batch["disc"].shape != (b, t - 1, len(self.config.disc_heads))
            or batch["cont"].shape != (b, t - 1, self.config.cont_dim)
            or batch["dt"].shape != (b, t - 1)
        ):
            raise ValueError(
                "Expected T+1 frame latents and T outgoing actions and durations"
            )
        if self.outcomes is not None and any(
            key not in batch or batch[key].shape != (b, t - 1)
            for key in ("reward", "terminated")
        ):
            raise ValueError("Expected per-transition reward and terminated labels")
        state = batch.get("state")
        self._check_state(state, z.shape[:2])
        controls = (
            batch["disc"],
            batch["cont"],
            batch["dt"],
            None if state is None else state[:, :-1],
        )
        target = z[:, 1:]
        pred, hidden, _ = self.predictor(z[:, :-1], controls)
        mse = F.mse_loss(pred.float(), target)
        sigma = torch.rand(*target.shape[:2], device=z.device)
        eps = torch.randn_like(target)
        noisy = torch.lerp(target, eps, sigma[..., None, None])
        velocity = self.diffuser(noisy, sigma, pred, self.diffuser.condition(*controls))
        flow = F.mse_loss(velocity.float(), eps - target)
        total = mse + flow
        metrics = {"predictor_mse": mse.detach(), "flow_mse": flow.detach()}
        # Keep the paper's predictor objective isolated from auxiliary tasks.
        if self.outcomes is not None:
            outcomes, logs = self.outcomes.loss(
                hidden.detach(), batch["reward"], batch["terminated"]
            )
            total = total + outcomes
            metrics.update(logs)
        if state is not None:
            delta = symlog(state[:, 1:]) - symlog(state[:, :-1])
            state_loss = F.smooth_l1_loss(self.state_delta(hidden.detach()), delta)
            total = total + state_loss
            metrics["state_loss"] = state_loss.detach()
        return total, metrics

    @torch.no_grad()
    def init_memory(self, init_obs_or_z, *, init_state=None, is_latent=False):
        if init_obs_or_z is None or (not is_latent and self.codec is None):
            raise ValueError("Provide one seed latent or an RGB frame with a codec")
        x = init_obs_or_z.to(self.device)
        if x.ndim == (3 if is_latent else 4):
            x = x.unsqueeze(0)
        z = x.float() if is_latent else self.codec.encode(x)
        if z.ndim != 4 or z.shape[1:] != (1, self.tokens, ImageCodec.latent_channels):
            raise ValueError("Expected a single seed frame per sample")
        if init_state is not None:
            init_state = init_state.to(self.device).float()
            if init_state.ndim == 1:
                init_state = init_state.unsqueeze(0)
        self._check_state(init_state, (z.size(0),))
        return WorldMemory(z=z, state=init_state)

    @torch.no_grad()
    def step(
        self,
        mem,
        disc_action,
        cont_action,
        *,
        dt=None,
        decode=True,
        steps=10,
        state_steps=8,
        fixed_eps=None,
        state_only=False,
        render_agents=None,
        game_id=None,
    ):
        if self.training:
            raise RuntimeError(
                "Call eval() before interactive rollouts to disable tube masking"
            )
        if (
            state_only
            or game_id is not None
            or (render_agents is not None and list(render_agents) not in ([], [0]))
        ):
            raise ValueError(
                "Expected a single-view image or state-conditioned image rollout"
            )
        if steps < 1:
            raise ValueError("At least one Euler step is required")
        z = mem.z
        b = z.size(0)
        self._check_state(mem.state, (b,))
        dt = 1 / self.config.video_fps if dt is None else dt
        controls = (
            disc_action.to(z.device).reshape(b, 1, len(self.config.disc_heads)),
            cont_action.to(z.device).reshape(b, 1, self.config.cont_dim),
            torch.as_tensor(dt, device=z.device).reshape(-1, 1).expand(b, 1),
            None if mem.state is None else mem.state[:, None],
        )
        pred, hidden, cache = self.predictor(z, controls, mem.pred_mem)
        condition = self.diffuser.condition(*controls)
        if fixed_eps is not None and fixed_eps.shape != z.shape:
            raise ValueError(
                "Sampling noise must have the same shape as the seed latent"
            )
        sample = torch.randn_like(z) if fixed_eps is None else fixed_eps.to(z)
        for i in range(steps, 0, -1):
            sigma = z.new_full((b, 1), i / steps)
            sample = sample - self.diffuser(sample, sigma, pred, condition) / steps
        out = WorldStep(z_next=sample)
        if decode and (render_agents is None or len(render_agents)):
            if self.codec is None:
                raise ValueError("RGB decoding requires an image codec")
            out.frames = self.codec.decode(sample).unsqueeze(1)
        if self.outcomes is not None:
            reward, done = self.outcomes.predict(hidden)
            out.reward, out.done = reward.reshape(b, 1, 1), done.reshape(b, 1)
        state = None
        if self.state_delta is not None:
            state = symexp(symlog(mem.state) + self.state_delta(hidden[:, 0]))
            out.state = state[:, None]
        return out, WorldMemory(z=sample, state=state, pred_mem=cache)
