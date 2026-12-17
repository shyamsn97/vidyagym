"""Unified 1:1 `VidyaEnv` drop-in `WorldModelEnv` (`N >= 1` agents, WDDQ `fixed_eps` resampling, `group ∈ {1,2,4}`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from vidyagym.data.codec import ActionCodec
from vidyagym.train.wm.core import BaseWorldModel, WorldMemory


def _default_single_action_space(disc_heads: Sequence[int], cont_dim: int) -> gym.spaces.Dict:
    spaces: dict[str, gym.Space] = {}
    if disc_heads:
        spaces["disc"] = gym.spaces.MultiDiscrete(np.asarray(disc_heads, dtype=np.int64))
    else:
        spaces["disc"] = gym.spaces.Box(low=0, high=0, shape=(0,), dtype=np.int64)
    spaces["cont"] = gym.spaces.Box(low=-1.0, high=1.0, shape=(int(cont_dim),), dtype=np.float32)
    return gym.spaces.Dict(spaces)


class WorldModelEnv(gym.Env):
    """Drop-in `gymnasium.Env` over any `BaseWorldModel` matching `VidyaEnv` spaces & API (`N >= 1`).

    - `mode="state"`: steps native-tick (`C_t = 1`) `FlowStateDynamics` directly (~200-500 FPS RL).
    - `mode="video"`: steps WDDQ Predictor + SpatialDiffuser + frozen codec with WDDQ `fixed_eps` resampling.
    - `mode="scwm"`: steps Tier-2 state dynamics AND renders state-grounded RGB side-by-side.
    - `group ∈ {1, 2, 4}`:
        * `group=1` *(default)*: 1 action -> 1 crisp `(H, W, 3) uint8` frame (zero latency; commits `WorldMemory`
          only on the final sub-step of each `temporal_chunk` so latent distribution matches training 100%).
        * `group=4`: ~2.5x faster FPS for RL rollouts using 4-frame action repeat (same trained checkpoint).
    - `N == 1`: single-agent `obs`, `action`, `reward: float`, `terminated: bool`, `truncated: bool`.
    - `N > 1`: dict-keyed `{aid: obs}`, `{aid: action}`, `{aid: float}`, `{aid: bool, "__all__": bool}`
      with optional `render_agents` subset (mirroring `VidyaEnv`'s `capture_agents`).
    """

    def __init__(
        self,
        model: BaseWorldModel,
        seed_clips: Sequence[dict[str, Any]],
        *,
        mode: Literal["state", "video", "scwm"] = "video",
        group: int = 1,
        action_space: gym.Space | None = None,
        render_agents: Sequence[str | int] | None = None,
        sample_steps: int | None = None,
        state_steps: int = 8,
        max_steps: int = 128,
        done_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if not seed_clips:
            raise ValueError("`seed_clips` must contain at least one initial clip dict")
        if mode not in ("state", "video", "scwm"):
            raise ValueError(f"Unsupported mode {mode!r}; choose from ('state', 'video', 'scwm')")

        self.model = model.eval()
        self.seed_clips = list(seed_clips)
        self.mode = mode
        if sample_steps is None:
            schedule = getattr(model.config, "scheduler_sigmas", None)
            sample_steps = len(schedule) - 1 if schedule else 10
        self.sample_steps = int(sample_steps)
        self.state_steps = int(state_steps)
        self.max_steps = int(max_steps)
        self.done_threshold = float(done_threshold)

        cfg = self.model.config
        self.temporal_chunk = max(int(cfg.temporal_chunk), 1)
        self.group = max(1, min(int(group), self.temporal_chunk))
        self.n_agents = max(int(getattr(cfg, "n_agents", 1)), 1)
        self.agent_ids: tuple[str, ...] = tuple(
            getattr(cfg, "agent_ids", [f"agent_{i}" for i in range(self.n_agents)])
        )
        if self.agent_ids == ("agent_0",) and self.n_agents > 1:
            self.agent_ids = tuple(f"agent_{i}" for i in range(self.n_agents))
        if len(self.agent_ids) != self.n_agents or len(set(self.agent_ids)) != self.n_agents:
            raise ValueError("Expected one distinct agent ID per model slot")
        self.agents = self.agent_ids  # Also used by the data, BC and PPO helpers.
        self.n_disc = len(cfg.disc_heads)
        self.cont_dim = int(cfg.cont_dim)
        self.state_dim = int(cfg.state_dim)
        self._is_visual_codec = str(cfg.codec_type) != "state_only"

        # Resolve `render_agents` subset (mirrors VidyaEnv's `capture_agents`)
        if render_agents is None:
            self._render_indices: list[int] = list(range(self.n_agents))
        else:
            id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
            self._render_indices = [
                id_to_idx[a] if isinstance(a, str) else int(a) for a in render_agents
            ]
        self._render_agent_ids: tuple[str, ...] = tuple(self.agent_ids[i] for i in self._render_indices)

        # Build 1:1 VidyaEnv-compatible `action_space` + `ActionCodec`
        self._action_codecs: dict[str, ActionCodec] = {}
        if action_space is not None:
            # VidyaEnv is keyed even for one agent; this env returns a bare singleton.
            if self.n_agents == 1 and isinstance(action_space, gym.spaces.Dict) and self.agents[0] in action_space.spaces:
                action_space = action_space[self.agents[0]]
            self.action_space = action_space
            if self.n_agents > 1 and isinstance(action_space, gym.spaces.Dict) and all(
                aid in action_space.spaces for aid in self.agent_ids
            ):
                for aid in self.agent_ids:
                    self._action_codecs[aid] = ActionCodec(action_space.spaces[aid])
            else:
                codec = ActionCodec(action_space)
                for aid in self.agent_ids:
                    self._action_codecs[aid] = codec
        else:
            single_as = _default_single_action_space(cfg.disc_heads, self.cont_dim)
            self.action_space = (
                gym.spaces.Dict({aid: single_as for aid in self.agent_ids})
                if self.n_agents > 1
                else single_as
            )

        # Build 1:1 VidyaEnv-compatible `observation_space`
        self.observation_space = self._build_observation_space(cfg)

        # Pure functional rollout memory + WDDQ sub-chunk resampling buffers
        self._mem: WorldMemory | None = None
        self._chunk_eps: Tensor | None = None
        self._disc_buf: Tensor | None = None
        self._cont_buf: Tensor | None = None
        self._sub = 0
        self._step_count = 0

    def _build_observation_space(self, cfg: Any) -> gym.Space:
        def _agent_obs_space(has_pixels: bool) -> gym.spaces.Dict:
            sp: dict[str, gym.Space] = {}
            if has_pixels and self.mode != "state":
                if self._is_visual_codec:
                    h, w = int(cfg.frame_hw[0]), int(cfg.frame_hw[1])
                    sp["pixels"] = gym.spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8)
                else:
                    sp["pixels"] = gym.spaces.Box(
                        low=-np.inf, high=np.inf, shape=(int(cfg.latent_channels),), dtype=np.float32
                    )
            if self.state_dim > 0 and self.mode in ("state", "scwm"):
                sp["state"] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32)
            return gym.spaces.Dict(sp)

        if self.n_agents == 1:
            return _agent_obs_space(has_pixels=(0 in self._render_indices))
        return gym.spaces.Dict(
            {aid: _agent_obs_space(has_pixels=(i in self._render_indices)) for i, aid in enumerate(self.agent_ids)}
        )

    def _encode_single_agent_action(self, aid: str, action: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(action, tuple) and len(action) == 2:
            disc = np.asarray(action[0], dtype=np.int64).reshape(-1)
            cont = np.asarray(action[1], dtype=np.float32).reshape(-1)
            return disc, cont
        if aid in self._action_codecs:
            return self._action_codecs[aid].encode(action)
        if isinstance(action, Mapping) and ("disc" in action or "cont" in action):
            disc = np.asarray(action.get("disc", np.zeros(self.n_disc, dtype=np.int64)), dtype=np.int64).reshape(-1)
            cont = np.asarray(action.get("cont", np.zeros(self.cont_dim, dtype=np.float32)), dtype=np.float32).reshape(-1)
            return disc, cont
        raise TypeError(
            f"Unsupported action format {type(action).__name__}; pass a Gym action matching `action_space`, "
            "`(disc, cont)` tuple, or `{'disc': ..., 'cont': ...}` dict."
        )

    def _encode_joint_action(self, action: Any) -> tuple[Tensor, Tensor]:
        """Encode 1-tick action (single-agent or `{aid: action}` dict) -> `(disc: (1, N, K), cont: (1, N, C))`."""
        disc_list: list[np.ndarray] = []
        cont_list: list[np.ndarray] = []
        if self.n_agents == 1:
            d, c = self._encode_single_agent_action(self.agent_ids[0], action)
            disc_list.append(d)
            cont_list.append(c)
        else:
            if not isinstance(action, Mapping):
                raise TypeError(f"Multi-agent env (N={self.n_agents}) expects dict action keyed by {self.agent_ids}")
            for aid in self.agent_ids:
                a_i = action.get(aid, {"disc": np.zeros(self.n_disc, dtype=np.int64), "cont": np.zeros(self.cont_dim, dtype=np.float32)})
                d, c = self._encode_single_agent_action(aid, a_i)
                disc_list.append(d)
                cont_list.append(c)
        disc_t = torch.from_numpy(np.stack(disc_list, axis=0)).unsqueeze(0)  # (1, N, K)
        cont_t = torch.from_numpy(np.stack(cont_list, axis=0)).unsqueeze(0)  # (1, N, C)
        return disc_t, cont_t

    def _frame_to_obs_pixels(self, frame_tensor: Tensor) -> np.ndarray:
        """Convert `(3, H, W)` `[0, 1]` float RGB -> `(H, W, 3)` `uint8` (or float32 state_only array)."""
        arr = frame_tensor.detach().cpu().float().numpy()
        if self._is_visual_codec and arr.ndim == 3 and arr.shape[0] == 3:
            return np.clip(np.round(arr.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        return arr.astype(np.float32)

    def _format_obs(
        self,
        *,
        pixels_by_agent: dict[str, np.ndarray | None],
        state_vec: np.ndarray | None,
    ) -> dict[str, Any]:
        def agent_obs(aid):
            fields = {}
            if self.mode != "state" and aid in self._render_agent_ids:
                fields["pixels"] = pixels_by_agent.get(aid)
            if self.state_dim and self.mode in ("state", "scwm"):
                fields["state"] = state_vec
            return fields

        if self.n_agents == 1:
            return agent_obs(self.agent_ids[0])
        return {aid: agent_obs(aid) for aid in self.agent_ids}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        del options
        rng = np.random.default_rng(seed)
        clip = self.seed_clips[int(rng.integers(len(self.seed_clips)))]

        is_latent = bool(clip.get("is_latent", "init_z" in clip and "init_obs" not in clip))
        init_in = clip.get("init_z") if is_latent else clip.get("init_obs")
        init_state = clip.get("init_state")
        if init_in is None and not is_latent and self.model.config.codec_type == "taesd":
            rgb = np.asarray(clip.get("init_rgb"))
            if rgb.dtype != np.uint8 or rgb.shape != (*self.model.config.frame_hw, 3):
                raise ValueError("Expected a seed RGB frame matching the model's HWC uint8 space")
            init_in = torch.as_tensor(rgb).permute(2, 0, 1)[None].float() / 255

        self._mem = self.model.init_memory(
            torch.as_tensor(init_in) if init_in is not None else None,
            init_state=torch.as_tensor(init_state) if init_state is not None else None,
            is_latent=is_latent,
        )
        self._chunk_eps = None
        self._disc_buf = torch.zeros(1, self.n_agents, self.temporal_chunk, self.n_disc, dtype=torch.long)
        self._cont_buf = torch.zeros(1, self.n_agents, self.temporal_chunk, self.cont_dim, dtype=torch.float32)
        self._sub = 0
        self._step_count = 0

        init_rgb = clip.get("init_rgb")
        if isinstance(init_rgb, Mapping):
            px_map = {aid: init_rgb.get(aid) for aid in self.agent_ids}
        else:
            px_map = {aid: init_rgb for aid in self._render_agent_ids}
        st_np = np.asarray(init_state, dtype=np.float32).reshape(-1) if init_state is not None else None
        obs = self._format_obs(pixels_by_agent=px_map, state_vec=st_np)
        return obs, {"mode": self.mode, "group": self.group, "render_agents": self._render_agent_ids}

    def step(self, action: Any) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        if self.mode != "state":
            return self._step_video([action] * min(self.group, self.temporal_chunk - self._sub))
        if self._mem is None:
            raise RuntimeError("Call `reset()` before `step()`")

        disc_tick, cont_tick = self._encode_joint_action(action)  # (1, N, K), (1, N, C)

        out, self._mem = self.model.step(
            self._mem, disc_tick, cont_tick, decode=False, state_only=True, state_steps=self.state_steps
        )
        self._step_count += 1
        rew_vec = out.reward[0, :, 0].detach().cpu().numpy() if out.reward is not None else np.zeros(self.n_agents, dtype=np.float32)
        done_prob = float(out.done[0, 0].item()) if out.done is not None else 0.0
        terminated = done_prob >= self.done_threshold
        truncated = (self._step_count >= self.max_steps) and not terminated
        st_np = out.state[0, 0].detach().cpu().numpy() if out.state is not None else None
        obs = self._format_obs(pixels_by_agent={}, state_vec=st_np)
        info: dict[str, Any] = {
            "mode": self.mode,
            "has_outcomes": out.reward is not None and out.done is not None,
            "done_prob": done_prob,
            "uncertainty": float(out.uncertainty[0, 0].item()) if out.uncertainty is not None else None,
        }
        return self._pack_step_output(obs, rew_vec, terminated, truncated, info)

    def step_sequence(self, actions: Sequence[Any]) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        """Consume one decision's distinct subactions in one full video chunk."""
        if self.mode == "state" or self._sub or len(actions) != self.temporal_chunk or self.group != self.temporal_chunk:
            raise ValueError("step_sequence requires a full video chunk at a decision boundary")
        return self._step_video(actions)

    def _step_video(self, actions: Sequence[Any]) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        if self._mem is None:
            raise RuntimeError("Call `reset()` before `step()`")
        assert self._disc_buf is not None and self._cont_buf is not None and self._mem.z is not None
        sub_start = self._sub
        sub_end = sub_start + len(actions)
        for slot, action in enumerate(actions, start=sub_start):
            disc_tick, cont_tick = self._encode_joint_action(action)
            self._disc_buf[:, :, slot, :] = disc_tick
            self._cont_buf[:, :, slot, :] = cont_tick

        if self._chunk_eps is None:
            if hasattr(self.model, "_tokens_to_grid") and hasattr(self.model.config, "grid_hw"):
                cfg = self.model.config
                h_l = int(cfg.grid_hw[0]) * int(cfg.patch_size)
                w_l = int(cfg.grid_hw[1]) * int(cfg.patch_size)
                c_lat = int(cfg.latent_channels)
                self._chunk_eps = torch.randn(
                    (max(int(self.sample_steps), 1), 1, 1, c_lat, h_l, w_l),
                    device=self._mem.z.device,
                    dtype=torch.float32,
                )
            else:
                noise = self.np_random.standard_normal(tuple(self._mem.z.shape), dtype=np.float32)
                self._chunk_eps = torch.from_numpy(noise).to(self._mem.z)

        # Pure functional call: does NOT mutate `self._mem` until the chunk completes!
        out, candidate_mem = self.model.step(
            self._mem,
            self._disc_buf,
            self._cont_buf,
            decode=True,
            steps=self.sample_steps,
            state_steps=self.state_steps,
            render_agents=self._render_indices,
            fixed_eps=self._chunk_eps,
        )

        # A terminal inside a chunk ends the transition at that slot, inclusive.
        done_slice = out.done[0, sub_start:sub_end] if out.done is not None else torch.zeros(len(actions))
        hits = (done_slice >= self.done_threshold).nonzero()
        terminated = bool(hits.numel())
        if terminated:
            done_slice = done_slice[: int(hits[0, 0]) + 1]
            sub_end = sub_start + len(done_slice)
        last_idx = sub_end - 1
        px_map: dict[str, np.ndarray | None] = {}
        chunk_frames: dict[str, np.ndarray] = {}
        if out.frames is not None:
            if out.frames.shape[1] != len(self._render_agent_ids):
                raise ValueError("The renderer did not provide one POV per requested agent")
            for r_pos, aid in enumerate(self._render_agent_ids):
                # out.frames: (1, N_render, C_t, ...)
                px_map[aid] = self._frame_to_obs_pixels(out.frames[0, r_pos, last_idx])
                chunk_frames[aid] = np.stack(
                    [self._frame_to_obs_pixels(out.frames[0, r_pos, k]) for k in range(sub_start, sub_end)],
                    axis=0,
                )

        st_np = out.state[0, last_idx].detach().cpu().numpy() if out.state is not None else None
        rew_vec = (
            out.reward[0, :, sub_start:sub_end].sum(dim=-1).detach().cpu().numpy()
            if out.reward is not None
            else np.zeros(self.n_agents, dtype=np.float32)
        )
        # Commit `candidate_mem` ONLY on the final sub-step of the chunk (identical to training distribution!)
        self._sub = sub_end
        committed = False
        if self._sub >= self.temporal_chunk:
            self._mem = candidate_mem
            self._chunk_eps = None
            self._disc_buf.zero_()
            self._cont_buf.zero_()
            self._sub = 0
            committed = True

        self._step_count += 1
        truncated = (self._step_count >= self.max_steps) and not terminated
        obs = self._format_obs(pixels_by_agent=px_map, state_vec=st_np)
        info = {
            "mode": self.mode,
            "has_outcomes": out.reward is not None and out.done is not None,
            "group": self.group,
            "sub_step": last_idx,
            "committed": committed,
            "done_probs": done_slice.detach().cpu().numpy(),
            "uncertainty": float(out.uncertainty[0, last_idx].item()) if out.uncertainty is not None else None,
            "chunk_frames": chunk_frames.get(self.agent_ids[0]) if self.n_agents == 1 else chunk_frames,
        }
        return self._pack_step_output(obs, rew_vec, terminated, truncated, info)

    def _pack_step_output(
        self,
        obs: dict[str, Any],
        rew_vec: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        if self.n_agents == 1:
            return obs, float(rew_vec[0]), terminated, truncated, info
        rewards = {aid: float(rew_vec[i]) for i, aid in enumerate(self.agent_ids)}
        terms = {aid: terminated for aid in self.agent_ids}
        terms["__all__"] = terminated
        truncs = {aid: truncated for aid in self.agent_ids}
        truncs["__all__"] = truncated
        return obs, rewards, terms, truncs, info


class JointPreviewEnv(WorldModelEnv):
    """Single-boundary Gym preview for public fixed rosters, one camera per player."""

    def __init__(self, model, seed_clips, **options):
        c = model.config
        if c.view_owners and c.view_owners != list(range(c.n_agents)):
            raise ValueError("For arbitrary camera layouts use JointWorldModel.step(requested_views=...)")
        mode = ("scwm" if c.state_dim else "video") if c.view_owners else "state"
        if options.pop("mode", mode) != mode or options.pop("group", 1) != 1:
            raise ValueError("Preview requires the checkpoint modalities and one action per tick")
        super().__init__(model, seed_clips, mode=mode, **options)
        if len(set(self._render_indices)) != len(self._render_indices) or any(
            i < 0 or i >= self.n_agents for i in self._render_indices
        ):
            raise ValueError("Expected unique camera owners from the roster")

    def _observe(self, pixels):
        result = {}
        for i, aid in enumerate(self.agent_ids):
            obs = {}
            if aid in pixels:
                obs["pixels"] = pixels[aid]
            if self._mem.state is not None:
                obs["state"] = self._mem.state[0, i].cpu().numpy().copy()
            result[aid] = obs
        return result if self.n_agents > 1 else result[self.agent_ids[0]]

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        clip = self.seed_clips[int(self.np_random.integers(len(self.seed_clips)))]
        pixels = {}
        init = None
        if self._is_visual_codec:
            rgb = clip["init_rgb"]
            if isinstance(rgb, Mapping):
                rgb = np.stack([rgb[aid] for aid in self.agent_ids])
            rgb = np.asarray(rgb)
            if self.n_agents == 1 and rgb.ndim == 3:
                rgb = rgb[None]
            if rgb.shape != (self.n_agents, *self.model.config.frame_hw, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected uint8 RGB seeds for all tracked agents")
            init = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float() / 255
            pixels = {self.agent_ids[i]: rgb[i].copy() for i in self._render_indices}
        state = None
        if self.state_dim:
            state = torch.as_tensor(clip["init_state"]).reshape(1, self.n_agents, self.state_dim)
        entities = None
        if self.model.config.entity_dim:
            entities = torch.as_tensor(clip["entities"]).unsqueeze(0)
        self._mem = self.model.init_memory(init, init_state=state, entities=entities)
        self._step_count = 0
        return self._observe(pixels), {"mode": self.mode, "preview": True}

    def step(self, action):
        if self._mem is None:
            raise RuntimeError("Call reset() before step()")
        if self.n_agents > 1 and (not isinstance(action, Mapping) or set(action) != set(self.agent_ids)):
            raise ValueError("Supply one action per agent")
        disc, cont = self._encode_joint_action(action)
        out, self._mem = self.model.step(self._mem, disc, cont, requested_views=self._render_indices)
        pixels = {}
        if out.frames is not None:
            pixels = {aid: self._frame_to_obs_pixels(out.frames[0, j, 0])
                      for j, aid in enumerate(self._render_agent_ids)}
        self._step_count += 1
        terminated = out.done is not None and float(out.done[0, 0]) >= self.done_threshold
        truncated = not terminated and self._step_count >= self.max_steps
        rewards = out.reward[0, :, 0].cpu().numpy() if out.reward is not None else np.zeros(self.n_agents)
        info = {"preview": True, "has_outcomes": out.reward is not None and out.done is not None}
        obs = self._observe(pixels)
        if terminated or truncated:
            self._mem = None
        return self._pack_step_output(obs, rewards, terminated, truncated, info)

    def step_sequence(self, actions):
        if len(actions) != 1:
            raise ValueError("Preview takes one joint action per step")
        return self.step(actions[0])
