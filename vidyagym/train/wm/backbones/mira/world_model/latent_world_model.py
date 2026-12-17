# MIRA (mira-wm/mira @ b6d49c53), Apache-2.0; see LICENSE.
# Modified by VidyaGym: relocated imports into VidyaGym; extracted latent-only methods, omitting codec, I/O and visualization.
"""Latent-only training and sampling methods for the paired RGB baseline."""

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from vidyagym.train.wm.backbones.mira.world_model.schedule import build_inference_schedule


class LatentWorldModel(nn.Module):
    """The concrete subclass supplies the codec layout, network and action encoder."""

    def diffusion_loss(self, z: Tensor, a: Tensor) -> dict[str, Tensor]:
        """Diagonal flow-matching loss given encoded latents ``z`` (b, t, h, w, c) and the action
        embedding ``a``. This is the whole training tail; MultiWrapperWorldModel reuses it with a
        tiled multi-player ``z`` and combined ``a`` so the loss logic cannot drift between the two
        forwards. The bos repeat uses ``z.shape[0]`` so the tiled ``z`` (whose batch dim differs from
        ``len(batch)``) is handled correctly."""
        # The past frames are always clean (un-noised) latents.
        shifted_z = None
        if self.config.use_clean_past:
            assert self.bos is not None
            shifted_z = torch.cat([self.bos[None, None].repeat(z.shape[0], 1, 1, 1, 1), z[:, :-1]], dim=1)

        # Diagonal loss: standard flow matching on the full batch.
        z_t, v, tau = self.prepare_training_inputs(z)
        pred_v = self.world_model(z_t, a, tau, clean_past=shifted_z)

        loss_diffusion = torch.nn.functional.mse_loss(pred_v.float(), v.float())
        outputs: dict[str, Tensor] = {
            "loss_total": loss_diffusion,
            "loss_diffusion": loss_diffusion,
        }

        if self.config.psd_weight > 0:
            # Deterministic PSD: compute the loss every step and add `psd_weight * loss_psd` to the
            # total. Exact gradient (no stochastic skipping), at the cost of always running the
            # three extra forward passes.
            loss_psd = self._compute_psdm_loss(z, a, shifted_z)
            outputs["loss_total"] = loss_diffusion + self.config.psd_weight * loss_psd
            outputs["loss_psd"] = loss_psd.detach()
        elif self.config.psd_loss_prob > 0:
            # Stochastic PSD: compute the (unweighted) loss on a fraction `psd_loss_prob` of steps,
            # skipping its three extra forward passes otherwise. The logged value is
            # importance-weighted by 1 / psd_loss_prob (and 0 on skipped steps) so its expectation
            # over steps equals the true PSD loss.
            loss_psd_logged = torch.zeros((), device=z.device)
            # Sample the keep/skip decision once and broadcast it so every rank takes the same
            # branch on a given step; otherwise some ranks run the three extra PSD forward passes
            # while others skip, and the idle ranks stall at the gradient all-reduce.
            do_psd = torch.rand((), device=z.device) < self.config.psd_loss_prob
            if torch.distributed.is_initialized():
                torch.distributed.broadcast(do_psd, src=0)
            if do_psd:
                loss_psd = self._compute_psdm_loss(z, a, shifted_z)
                outputs["loss_total"] = loss_diffusion + loss_psd
                loss_psd_logged = loss_psd.detach() / self.config.psd_loss_prob

            outputs["loss_psd"] = loss_psd_logged

        return outputs

    def _compute_psdm_loss(self, z: Tensor, a: Tensor, shifted_z: Tensor | None) -> Tensor:
        """PSD-M self-distillation loss: the student's long-range velocity (s -> t) regressed onto
        the midpoint two-hop teacher target (s -> u -> t, stop-grad). Runs three extra forward
        passes."""
        z_s, tau_s, tau_t = self.prepare_psdm_inputs(z)
        tau_u = (tau_s + tau_t) / 2  # midpoint gamma = 0.5

        # Student: long-range velocity from s to t.
        pred_v_st = self.world_model(
            z_s,
            a,
            tau_s,
            tau_delta=tau_t - tau_s,
            clean_past=shifted_z,
            activation_checkpointing=self.config.activation_checkpointing in (True, "psd-only"),
        )

        # Teacher: two-hop target through the midpoint u, with stop-gradient.
        with torch.no_grad():
            pred_v_su = self.world_model(z_s, a, tau_s, tau_delta=tau_u - tau_s, clean_past=shifted_z)
            x_su = z_s + (tau_u - tau_s) * pred_v_su
            pred_v_ut = self.world_model(x_su, a, tau_u, tau_delta=tau_t - tau_u, clean_past=shifted_z)
            v_target_st = 0.5 * pred_v_su + 0.5 * pred_v_ut

        return torch.nn.functional.mse_loss(pred_v_st.float(), v_target_st.float())

    def prepare_training_inputs(self, z_1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_0 = torch.randn_like(z_1)
        v = z_1 - z_0

        # Sample the flow-matching time tau per latent frame.
        tau = self.sample_training_tau(z_1)
        z_t = tau * z_1 + (1 - tau) * z_0

        return z_t, v, tau

    def sample_training_tau(self, z_1: Tensor) -> Tensor:
        batch_size, n_latents = z_1.shape[:2]
        device = z_1.device
        tau = torch.rand(batch_size, n_latents, device=device)

        return rearrange(tau, "b t -> b t 1 1 1")

    def prepare_psdm_inputs(self, z_1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_0 = torch.randn_like(z_1)
        tau_s, tau_t = self.sample_upper_triangle_tau(z_1)
        z_s = tau_s * z_1 + (1 - tau_s) * z_0
        return z_s, tau_s, tau_t

    def sample_upper_triangle_tau(self, z_1: Tensor) -> tuple[Tensor, Tensor]:
        """Sample (s, t) uniformly from the upper triangle 0 <= s < t <= 1."""
        batch_size, n_latents = z_1.shape[:2]
        device = z_1.device
        a = torch.rand(batch_size, n_latents, device=device)
        b = torch.rand(batch_size, n_latents, device=device)
        s = rearrange(torch.min(a, b), "b t -> b t 1 1 1")
        t = rearrange(torch.max(a, b), "b t -> b t 1 1 1")
        return s, t

    def denoise_streaming(
        self,
        z_t: Tensor,
        a: Tensor,
        streaming_kv_caches=None,
        n_diffusion_steps=10,
        noise_level: float | None = 0.2,
        schedule_type: str = "linear_quadratic",
    ):
        """Denoise the last latent frame, streaming the context through a kv-cache.

        Args:
            z_t: ``(b t h w c)`` with the last latent being complete gaussian noise.
            a: ``(b t c)`` action conditioning.
            streaming_kv_caches: List of per-layer kv caches, or None to initialise from context.
            n_diffusion_steps: Number of integration steps.
            noise_level: Noise level at which the finished frame is stored in the kv cache (an extra
                forward pass re-noises it to ``tau = 1 - noise_level``). None skips that extra pass
                and caches the frame as seen by the final diffusion step instead.
            schedule_type: Sampling-schedule shape passed to ``build_inference_schedule``.

        Returns:
            ``(z_t, streaming_kv_caches)``.
        """
        batch_size, n_latents = z_t.shape[:2]
        n_context_latents = n_latents - 1
        device = z_t.device
        timesteps = build_inference_schedule(n_diffusion_steps, device, schedule_type)
        delta_ts = timesteps[1:] - timesteps[:-1]

        # Initialise streaming_kv_caches
        if (n_context_latents > 0) and streaming_kv_caches is None:
            context_clean_past = None
            if self.config.use_clean_past:
                assert self.bos is not None
                context_clean_past = torch.cat([self.bos.repeat(batch_size, 1, 1, 1, 1), z_t[:, :-2]], dim=1)
            context_tau = torch.ones((batch_size, n_context_latents, 1, 1, 1), device=device, dtype=z_t.dtype)
            z_t_prefix = z_t[:, :-1]

            _, streaming_kv_caches = self.world_model(
                z_t_prefix,
                a[:, :-1],
                context_tau,
                return_kv=True,
                clean_past=context_clean_past,
            )

        # The past frame is always a clean (un-noised) latent.
        clean_past = z_t[:, -2:-1] if self.config.use_clean_past else None

        last_kv_cache = None
        for step_idx, (timestep, delta_t) in enumerate(zip(timesteps[:-1], delta_ts)):
            tau = timestep * torch.ones((batch_size, 1, 1, 1, 1), device=device, dtype=z_t.dtype)
            # PSD-trained models take the integration-step size as input; None means no delta.
            tau_delta = delta_t * torch.ones_like(tau) if self.config.psd_enabled else None
            # With noise_level=None, reuse the final step's forward to also produce
            # the kv cache instead of running a dedicated call after the loop.
            return_kv = noise_level is None and step_idx == len(delta_ts) - 1

            pred_v = self.world_model(
                z_t[:, -1:],
                a[:, -1:],
                tau,
                tau_delta=tau_delta,
                kv_caches=streaming_kv_caches,
                return_kv=return_kv,
                clean_past=clean_past,
            )
            if return_kv:
                pred_v, last_kv_cache = pred_v

            z_t[:, -1:] += delta_t * pred_v

        if noise_level is not None:
            # update streaming kv cache
            # add noise on last frame
            current_tau = (1 - noise_level) * torch.ones(
                (batch_size, 1, 1, 1, 1), device=device, dtype=z_t.dtype
            )
            current_z_t = current_tau * z_t[:, -1:] + (1 - current_tau) * torch.randn_like(z_t[:, -1:])
            current_z_t = current_z_t.to(dtype=z_t.dtype)
            _, last_kv_cache = self.world_model(
                current_z_t,
                a[:, -1:],
                current_tau,
                kv_caches=streaming_kv_caches,
                return_kv=True,
                clean_past=clean_past,
            )

        assert streaming_kv_caches is not None and last_kv_cache is not None
        n_register_tokens = self.config.n_register_tokens
        for i in range(len(streaming_kv_caches)):
            if streaming_kv_caches[i] is not None:
                k_ctx, v_ctx = streaming_kv_caches[i]
                new_k, new_v = last_kv_cache[i]
                streaming_kv_caches[i] = (
                    torch.cat(
                        [k_ctx[:, :n_register_tokens], k_ctx[:, n_register_tokens + 1 :], new_k],
                        dim=1,
                    ).clone(),
                    torch.cat(
                        [v_ctx[:, :n_register_tokens], v_ctx[:, n_register_tokens + 1 :], new_v],
                        dim=1,
                    ).clone(),
                )

        return z_t, streaming_kv_caches

    def set_inference_context(self, n_context_frames: int) -> None:
        """Override how many frames the autoregressive rollout conditions on (inference-only).

        ``n_context_frames`` is a rollout knob rather than a trained parameter, so an eval can shorten
        it to leave room for the rollout inside shorter clips. It must be a multiple of
        ``temporal_downsampling`` (so ``n_context_latents`` is exact) and smaller than the model window
        ``video.timesteps`` (so the rollout window ``n_context_latents + 1`` stays within the trained
        latent window). Updates ``config.n_context_frames``, ``n_context_frames`` and
        ``n_context_latents`` together so the loader, rollout, and metrics stay consistent.
        """
        if n_context_frames % self.temporal_downsampling != 0:
            raise ValueError(
                f"n_context_frames ({n_context_frames}) must be a multiple of "
                f"temporal_downsampling ({self.temporal_downsampling})."
            )
        if n_context_frames < 1 or n_context_frames >= self.config.video.timesteps:
            raise ValueError(
                f"n_context_frames ({n_context_frames}) must be in [1, video.timesteps="
                f"{self.config.video.timesteps})."
            )
        self.config.n_context_frames = n_context_frames
        self.n_context_frames = n_context_frames
        self.n_context_latents = n_context_frames // self.temporal_downsampling

    def normalize_tokens(self, z: Tensor) -> Tensor:
        return (z - self.latent_mean) / self.latent_std

    def unnormalize_tokens(self, z: Tensor) -> Tensor:
        return self.latent_std * z + self.latent_mean

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def action_temporal_downsampling(self):
        """Actions per LATENT frame. Used by action_encoder and n_action_steps."""
        return self.config.actions.target_fps * self.temporal_downsampling // self.config.video.fps

    @property
    def n_action_steps(self) -> int:
        """Raw action steps feeding the action encoder for a full training sequence: one window
        per latent frame after the first, each ``action_temporal_downsampling`` actions wide.
        Exposed so MultiWrapperWorldModel reuses the exact same action/latent alignment instead of
        recomputing it (which is easy to get wrong at temporal_downsampling > 1)."""
        n_latent_frames = self.config.video.timesteps // self.temporal_downsampling
        return (n_latent_frames - 1) * self.action_temporal_downsampling

    @property
    def actions_per_video_frame(self):
        """Actions per VIDEO frame. Used by visualize_batch (one-to-one with video frames)."""
        return self.config.actions.target_fps // self.config.video.fps
