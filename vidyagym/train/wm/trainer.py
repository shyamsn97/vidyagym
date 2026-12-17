"""Budget-aware two-stage trainer for `WaypointWorldModel` (FlowStateDynamics + Waypoint-1.5 LoRA).

Stage A (~1-2 min): Train native-tick (`C_t = 1`) `FlowStateDynamics` (state + reward + done + uncertainty).
Stage B (budgeted): Precompute frozen `taehv1_5` latents once, then fine-tune Waypoint-1.5 LoRA + zero-init
                    action/state adapters on the 4-step distilled sigma schedule, logging GT|Rollout MP4 videos
                    and PNG strips to W&B **at checkpoint intervals only**.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from vidyagym.data.dataset import VidyaDataset
from vidyagym.data.windows import (
    available_chunks,
    chunk_frame_offset,
    episode_dt,
    extract_global_state,
    max_state_windows,
    slice_chunk_window,
    slice_state_window,
)
from vidyagym.train.wm.codecs import precompute_latents
from vidyagym.train.wm.logging import MetricsLogger
from vidyagym.train.wm.waypoint import WaypointWorldModel, _LatentFeatureDiscriminator


class _AdapterEMA:
    """Lightweight EMA tracker over trainable Stage B adapter/LoRA parameters (Self-Forcing++ §8.1)."""

    def __init__(self, params: list[tuple[str, torch.nn.Parameter]], decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.params = params
        self.shadow: dict[str, Tensor] = {
            name: p.detach().float().clone() for name, p in params
        }

    @torch.no_grad()
    def update(self) -> None:
        if self.decay <= 0.0:
            return
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus = 1.0 - eff_decay
        for name, p in self.params:
            self.shadow[name].mul_(eff_decay).add_(p.detach().float(), alpha=one_minus)

    @contextmanager
    def apply_shadow(self) -> Iterator[None]:
        if self.decay <= 0.0 or self.num_updates == 0:
            yield
            return
        backup: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, p in self.params:
                backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in self.params:
                    p.copy_(backup[name])


def _psnr_uint8(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float32) - gt.astype(np.float32)) ** 2))
    if mse <= 1e-8:
        return 60.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def make_comparison_strip(gt_thwc: np.ndarray, pred_thwc: np.ndarray, *, n_cols: int = 6) -> np.ndarray:
    """Build a crisp `(2*H, n_cols*W, 3) uint8` PNG strip (top row = GT, bottom row = Rollout)."""
    t = min(gt_thwc.shape[0], pred_thwc.shape[0])
    if t <= 0:
        return np.zeros((32, 32, 3), dtype=np.uint8)
    idxs = np.linspace(0, t - 1, min(n_cols, t)).round().astype(int)
    top = np.concatenate([gt_thwc[i] for i in idxs], axis=1)
    bot = np.concatenate([pred_thwc[i] for i in idxs], axis=1)
    # 2px white divider between GT (top) and Rollout (bottom)
    sep = np.full((2, top.shape[1], 3), 255, dtype=np.uint8)
    return np.concatenate([top, sep, bot], axis=0)


def make_counterfactual_strip(
    a_thwc: np.ndarray, b_thwc: np.ndarray, *, n_cols: int = 6, diff_gain: float = 4.0
) -> np.ndarray:
    """Build a 3-row `(3*H+4, n_cols*W, 3) uint8` PNG strip (Row 1 = A, Row 2 = B, Row 3 = |A-B|*gain)."""
    t = min(a_thwc.shape[0], b_thwc.shape[0])
    if t <= 0:
        return np.zeros((32, 32, 3), dtype=np.uint8)
    idxs = np.linspace(0, t - 1, min(n_cols, t)).round().astype(int)
    diff = np.clip(np.abs(a_thwc[:t].astype(np.float32) - b_thwc[:t].astype(np.float32)) * diff_gain, 0, 255).astype(
        np.uint8
    )
    row_a = np.concatenate([a_thwc[i] for i in idxs], axis=1)
    row_b = np.concatenate([b_thwc[i] for i in idxs], axis=1)
    row_d = np.concatenate([diff[i] for i in idxs], axis=1)
    sep = np.full((2, row_a.shape[1], 3), 255, dtype=np.uint8)
    return np.concatenate([row_a, sep, row_b, sep, row_d], axis=0)


class StateSequenceDataset(Dataset):
    """Native-tick (`C_t = 1`) episode window sampler for `FlowStateDynamics` (strict split, zero leakage)."""

    def __init__(self, dataset: VidyaDataset, *, split: str = "train", seq_len: int = 32, state_dim: int = 19) -> None:
        self.seq_len = int(seq_len)
        self.state_dim = int(state_dim)
        self.episodes: list[tuple[Any, int]] = []
        self.stats = dataset.stats
        self.default_fps = float(dataset.info.get("video_fps") or dataset.info.get("fps") or 60.0)
        for idx, meta in enumerate(dataset.episodes):
            if meta.get("split", "train") != split:
                continue
            ep = dataset.read_episode(idx, load_video=False)
            n_win = max_state_windows(ep, self.seq_len)
            if n_win <= 0:
                continue
            self.episodes.append((ep, n_win))
        if not self.episodes:
            raise ValueError(
                f"No valid state windows for split={split!r} (seq_len={self.seq_len}, "
                f"episodes={len(dataset.episodes)})"
            )

    def __len__(self) -> int:
        return max(len(self.episodes) * 64, 1)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        ep, n_win = self.episodes[index % len(self.episodes)]
        start = int(np.random.randint(0, max(n_win, 1)))
        win = slice_state_window(
            ep,
            start=start,
            seq_len=self.seq_len,
            stats=self.stats,
            state_dim=self.state_dim,
            default_fps=self.default_fps,
        )
        return {
            "state": torch.from_numpy(win.state),
            "disc": torch.from_numpy(win.disc),
            "cont": torch.from_numpy(win.cont),
            "reward": torch.from_numpy(win.reward),
            "done": torch.from_numpy(win.done),
            "valid": torch.from_numpy(win.valid),
            "dt": torch.from_numpy(win.dt),
        }


class LatentChunkDataset(Dataset):
    """Samples aligned `(z, disc, cont, state_chunk, dt_chunk, reward, done, valid)` windows."""

    def __init__(
        self,
        dataset: VidyaDataset,
        latent_dir: str | Path,
        *,
        split: str = "train",
        seq_len: int = 16,
        temporal_chunk: int = 4,
        state_dim: int = 0,
    ) -> None:
        self.seq_len = int(seq_len)
        self.temporal_chunk = max(int(temporal_chunk), 1)
        self.state_dim = int(state_dim)
        self.stats = dataset.stats
        self.default_fps = float(dataset.info.get("video_fps") or dataset.info.get("fps") or 60.0)
        self.episodes: list[tuple[Any, np.ndarray, int]] = []
        lat_root = Path(latent_dir)

        for idx, meta in enumerate(dataset.episodes):
            if meta.get("split", "train") != split:
                continue
            ep_idx = int(meta["episode_idx"])
            lat_path = lat_root / f"ep_{ep_idx:06d}.npz"
            if not lat_path.is_file():
                continue
            with np.load(lat_path, allow_pickle=False) as arc:
                lat = arc["latents"].astype(np.float16)  # (T_lat, N, S_z, D_z)
            ep = dataset.read_episode(idx, load_video=False)
            n_chunks = min(int(lat.shape[0]), available_chunks(ep, self.temporal_chunk))
            if n_chunks < self.seq_len:
                continue
            self.episodes.append((ep, lat[:, 0], n_chunks))

        if not self.episodes:
            raise ValueError(
                f"No valid latent episodes found for split={split!r} (seq_len={self.seq_len}) in {lat_root}"
            )

    def __len__(self) -> int:
        return max(len(self.episodes) * 64, 1)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        ep, lat, n_chunks = self.episodes[index % len(self.episodes)]
        start = int(np.random.randint(0, max(n_chunks - self.seq_len + 1, 1)))
        win = slice_chunk_window(
            ep,
            start_chunk=start,
            n_chunks=self.seq_len,
            temporal_chunk=self.temporal_chunk,
            stats=self.stats,
            state_dim=self.state_dim,
            default_fps=self.default_fps,
        )
        z = torch.from_numpy(lat[start : start + self.seq_len].astype(np.float32))  # (L, S_z, D_z)
        done = (win.terminated | win.truncated).astype(np.float32)
        rew = win.reward[:, 0] if win.reward.shape[1] == 1 else win.reward
        out: dict[str, Tensor] = {
            "z": z,
            "disc": torch.from_numpy(win.disc[:, 0]),
            "cont": torch.from_numpy(win.cont[:, 0]),
            "dt_chunk": torch.from_numpy(win.dt_chunk),
            "reward": torch.from_numpy(rew),
            "done": torch.from_numpy(done),
            "valid": torch.from_numpy(win.valid),
        }
        if win.state_chunk is not None:
            out["state_chunk"] = torch.from_numpy(win.state_chunk)
        return out


def _sample_rollout_noise_trace(
    model: WaypointWorldModel,
    *,
    n_chunks: int,
    n_steps: int,
    device: str | torch.device,
    seed: int | None = None,
) -> list[Tensor]:
    """Generate deterministic per-chunk `(n_steps, 1, 1, C, H, W)` noise tensors."""
    cfg = model.config
    h_l = int(cfg.grid_hw[0]) * int(cfg.patch_size)
    w_l = int(cfg.grid_hw[1]) * int(cfg.patch_size)
    c_lat = int(cfg.latent_channels)
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    trace: list[Tensor] = []
    for _ in range(n_chunks):
        eps = torch.randn((n_steps, 1, 1, c_lat, h_l, w_l), generator=gen, dtype=torch.float32).to(device)
        trace.append(eps)
    return trace


@torch.no_grad()
def evaluate_waypoint_rollout(
    model: WaypointWorldModel,
    dataset: VidyaDataset,
    *,
    ep_idx: int,
    ctx_chunks: int = 4,
    rollout_chunks: int = 8,
    start_chunk: int | None = None,
    state_source: str = "predicted",
    seed: int | None = None,
    noise_trace: list[Tensor] | None = None,
    action_overrides: tuple[np.ndarray, np.ndarray] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run 4-step KV-cached open-loop rollout on one episode with exact v2/v1 alignment."""
    if state_source not in ("none", "supplied", "predicted"):
        raise ValueError(f"Unsupported state_source {state_source!r}; choose from ('none', 'supplied', 'predicted')")
    model.eval()
    ct = model.config.temporal_chunk
    default_fps = float(dataset.info.get("video_fps") or dataset.info.get("fps") or 60.0)
    ep = dataset.read_episode(ep_idx, load_video=True)
    assert ep.pixels is not None, "Episode has no recorded video pixels"

    h_t, w_t = int(model.config.frame_hw[0]), int(model.config.frame_hw[1])
    avail_chunks = available_chunks(ep, ct)
    win_chunks = min(ctx_chunks + rollout_chunks, avail_chunks)
    if win_chunks <= ctx_chunks:
        raise ValueError(
            f"Episode {ep_idx} has only {avail_chunks} chunks (need > ctx_chunks={ctx_chunks})"
        )
    if start_chunk is None:
        s_chunk = min(max(0, avail_chunks // 4), max(0, avail_chunks - win_chunks))
    else:
        s_chunk = max(0, min(int(start_chunk), max(0, avail_chunks - win_chunks)))

    offset = chunk_frame_offset(ep)
    px_start = offset + s_chunk * ct
    px_end = offset + (s_chunk + win_chunks) * ct
    px_raw = torch.from_numpy(ep.pixels[px_start:px_end, 0].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    if (px_raw.shape[2], px_raw.shape[3]) != (h_t, w_t):
        px_raw = torch.nn.functional.interpolate(px_raw, size=(h_t, w_t), mode="bilinear", align_corners=False)

    px_ctx = px_raw[: ctx_chunks * ct].unsqueeze(0).to(device)  # (1, ctx*ct, 3, H, W)
    z_ctx = model.codec.encode(px_ctx)  # (1, ctx_chunks, S_z, D_z)

    win = slice_chunk_window(
        ep,
        start_chunk=s_chunk,
        n_chunks=win_chunks,
        temporal_chunk=ct,
        stats=dataset.stats,
        state_dim=model.config.state_dim if state_source != "none" else 0,
        default_fps=default_fps,
    )

    prefix_disc = torch.from_numpy(win.disc[:ctx_chunks, 0]).unsqueeze(0).to(device)
    prefix_cont = torch.from_numpy(win.cont[:ctx_chunks, 0]).unsqueeze(0).to(device)
    prefix_dt = torch.from_numpy(win.dt_chunk[:ctx_chunks]).unsqueeze(0).to(device)
    prefix_state = (
        torch.from_numpy(win.state_chunk[:ctx_chunks]).unsqueeze(0).to(device)
        if win.state_chunk is not None and state_source != "none"
        else None
    )

    init_state = None
    if state_source == "predicted" and model.config.state_dim > 0 and ep.has_state:
        st_all = extract_global_state(ep, dataset.stats, model.config.state_dim)
        init_obs_idx = min(offset + (s_chunk + ctx_chunks) * ct - 1, st_all.shape[0] - 1)
        init_state = torch.from_numpy(st_all[init_obs_idx]).unsqueeze(0).to(device)

    mem = model.init_memory(
        z_ctx,
        init_state=init_state,
        is_latent=True,
        prefix_disc=prefix_disc,
        prefix_cont=prefix_cont,
        prefix_state=prefix_state,
        prefix_dt=prefix_dt,
    )

    actual_rollout = win_chunks - ctx_chunks
    n_steps = max(len(model.config.scheduler_sigmas) - 1, 1)
    if noise_trace is None:
        noise_trace = _sample_rollout_noise_trace(
            model, n_chunks=actual_rollout, n_steps=n_steps, device=device, seed=seed
        )

    gen_latents: list[Tensor] = []
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for c_i in range(actual_rollout):
        if action_overrides is not None:
            d_np = action_overrides[0][c_i]
            c_np = action_overrides[1][c_i]
        else:
            d_np = win.disc[ctx_chunks + c_i, 0]
            c_np = win.cont[ctx_chunks + c_i, 0]
        # Shape (1, 1, C_t, K) / (1, 1, C_t, C)
        d_chunk = torch.from_numpy(np.asarray(d_np, dtype=np.int64)).unsqueeze(0).unsqueeze(0)
        c_chunk = torch.from_numpy(np.asarray(c_np, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        dt_c = torch.tensor([[float(win.dt_chunk[ctx_chunks + c_i])]], dtype=torch.float32)
        st_ovr = None
        if state_source == "supplied" and win.state_chunk is not None:
            st_ovr = torch.from_numpy(win.state_chunk[ctx_chunks + c_i]).unsqueeze(0)

        step_out, mem = model.step(
            mem,
            d_chunk,
            c_chunk,
            decode=False,
            steps=n_steps,
            fixed_eps=noise_trace[c_i],
            dt_chunk=dt_c,
            state_override=st_ovr,
        )
        assert step_out.z_next is not None
        gen_latents.append(step_out.z_next)

    z_full = torch.cat([z_ctx, *gen_latents], dim=1)
    vid_full = model.decode_rollout(z_full, mem.pred_mem)[0].cpu()  # (win_chunks * ct, 3, H, W)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    gen_frames = actual_rollout * ct
    fps = gen_frames / elapsed

    pred_px = vid_full[ctx_chunks * ct : win_chunks * ct]  # (gen_frames, 3, H, W)
    gt_px = px_raw[ctx_chunks * ct : win_chunks * ct]  # (gen_frames, 3, H, W)

    pred_u8 = np.clip(np.round(pred_px.permute(0, 2, 3, 1).numpy() * 255.0), 0, 255).astype(np.uint8)
    gt_u8 = np.clip(np.round(gt_px.permute(0, 2, 3, 1).numpy() * 255.0), 0, 255).astype(np.uint8)

    psnr = _psnr_uint8(pred_u8, gt_u8)
    l1 = float(np.mean(np.abs(pred_u8.astype(np.float32) - gt_u8.astype(np.float32)) / 255.0))
    # Horizon PSNR curve (by quarter intervals)
    psnr_by_chunk = [
        round(_psnr_uint8(pred_u8[i * ct : (i + 1) * ct], gt_u8[i * ct : (i + 1) * ct]), 3)
        for i in range(actual_rollout)
    ]
    sbs_video = np.concatenate([gt_u8, pred_u8], axis=2)
    strip = make_comparison_strip(gt_u8, pred_u8, n_cols=6)
    return {
        "psnr_db": psnr,
        "psnr_by_chunk": psnr_by_chunk,
        "l1": l1,
        "fps": fps,
        "sbs_video": sbs_video,
        "strip": strip,
        "pred_u8": pred_u8,
        "gt_u8": gt_u8,
        "gen_frames": gen_frames,
        "start_chunk": s_chunk,
        "noise_trace": noise_trace,
    }


@torch.no_grad()
def evaluate_counterfactual_rollout(
    model: WaypointWorldModel,
    dataset: VidyaDataset,
    *,
    ep_idx: int,
    actions_a: tuple[np.ndarray, np.ndarray] | None = None,
    actions_b: tuple[np.ndarray, np.ndarray] | None = None,
    ctx_chunks: int = 4,
    rollout_chunks: int = 8,
    start_chunk: int | None = None,
    state_source: str = "none",
    seed: int = 0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run paired rollouts from identical prefix + identical 4-step noise with different actions."""
    ct = model.config.temporal_chunk
    n_steps = max(len(model.config.scheduler_sigmas) - 1, 1)
    noise_trace = _sample_rollout_noise_trace(
        model, n_chunks=rollout_chunks, n_steps=n_steps, device=device, seed=seed
    )

    if actions_b is None:
        # Default counterfactual B: all-zero (idle) actions vs dataset/A actions
        k_disc = len(model.config.disc_heads)
        c_dim = int(model.config.cont_dim)
        actions_b = (
            np.zeros((rollout_chunks, ct, k_disc), dtype=np.int64),
            np.zeros((rollout_chunks, ct, c_dim), dtype=np.float32),
        )

    res_a = evaluate_waypoint_rollout(
        model,
        dataset,
        ep_idx=ep_idx,
        ctx_chunks=ctx_chunks,
        rollout_chunks=rollout_chunks,
        start_chunk=start_chunk,
        state_source=state_source,
        noise_trace=noise_trace,
        action_overrides=actions_a,
        device=device,
    )
    res_b = evaluate_waypoint_rollout(
        model,
        dataset,
        ep_idx=ep_idx,
        ctx_chunks=ctx_chunks,
        rollout_chunks=rollout_chunks,
        start_chunk=res_a["start_chunk"],
        state_source=state_source,
        noise_trace=noise_trace,
        action_overrides=actions_b,
        device=device,
    )

    a_u8 = res_a["pred_u8"]
    b_u8 = res_b["pred_u8"]
    t = min(a_u8.shape[0], b_u8.shape[0])
    a_u8, b_u8 = a_u8[:t], b_u8[:t]
    abs_diff = np.abs(a_u8.astype(np.float32) - b_u8.astype(np.float32)) / 255.0
    l1_per_frame = abs_diff.mean(axis=(1, 2, 3))
    diff_l1 = float(l1_per_frame.mean())
    onset_candidates = np.where(l1_per_frame > 0.02)[0]
    onset_frame = int(onset_candidates[0]) if onset_candidates.size > 0 else -1

    diff_u8 = np.clip(abs_diff * 4.0 * 255.0, 0, 255).astype(np.uint8)
    sbs_video = np.concatenate([a_u8, b_u8, diff_u8], axis=2)
    strip = make_counterfactual_strip(a_u8, b_u8, n_cols=6)
    return {
        "diff_l1": diff_l1,
        "max_frame_diff_l1": float(l1_per_frame.max()) if t > 0 else 0.0,
        "onset_frame": onset_frame,
        "l1_per_frame": [round(float(x), 4) for x in l1_per_frame.tolist()],
        "a_psnr_vs_gt": res_a["psnr_db"],
        "b_psnr_vs_gt": res_b["psnr_db"],
        "sbs_video": sbs_video,
        "strip": strip,
        "gen_frames": t,
    }


@torch.no_grad()
def evaluate_state_rollout(
    model: WaypointWorldModel,
    dataset: VidyaDataset,
    *,
    ep_idx: int,
    horizon: int = 32,
    device: str = "cuda",
) -> dict[str, float]:
    """Open-loop native-tick (`C_t = 1`) rollout eval for `FlowStateDynamics`."""
    if model.state_dynamics is None or model.state_action_encoder is None:
        return {}
    model.eval()
    ep = dataset.read_episode(ep_idx, load_video=False)
    if not ep.has_state or ep.n_transitions <= 0:
        return {}
    default_fps = float(dataset.info.get("video_fps") or dataset.info.get("fps") or 60.0)
    st_gt = extract_global_state(ep, dataset.stats, model.config.state_dim)
    dt_arr = episode_dt(ep, default_fps=default_fps)
    h = min(horizon, ep.n_transitions, st_gt.shape[0] - 1)
    if h <= 0:
        return {}

    cur = torch.from_numpy(st_gt[0:1]).to(device)
    mem = model.init_memory(None, init_state=cur, is_latent=False)

    preds, rews, dones = [], [], []
    for t in range(h):
        d = torch.from_numpy(ep.disc_action[t : t + 1].astype(np.int64)).to(device)
        c = torch.from_numpy(ep.cont_action[t : t + 1].astype(np.float32)).to(device)
        dt_t = torch.tensor([[float(dt_arr[t])]], dtype=torch.float32, device=device)
        out, mem = model.step(mem, d, c, decode=False, state_only=True, state_steps=4, dt_chunk=dt_t)
        assert out.state is not None and out.reward is not None and out.done is not None
        preds.append(out.state[0, 0].cpu().numpy())
        rews.append(float(out.reward[0, 0, 0].item()))
        dones.append(float(out.done[0, 0].item()))

    pred_arr = np.stack(preds, axis=0)
    gt_arr = st_gt[1 : 1 + h]
    rmse = float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2)))
    gt_ret = float(ep.reward[:h, 0].sum())
    pred_ret = float(sum(rews))
    done_brier = float(np.mean((np.asarray(dones, dtype=np.float32) - ep.done[:h].astype(np.float32)) ** 2))
    return {"state_rmse": rmse, "return_mae": abs(pred_ret - gt_ret), "done_brier": done_brier}


class WaypointTrainer:
    """Budget-capped two-stage trainer (Stage A: `FlowStateDynamics`, Stage B: Waypoint-1.5 LoRA)."""

    def __init__(
        self,
        model: WaypointWorldModel,
        *,
        dataset: VidyaDataset,
        out_dir: str | Path,
        # Stage A (fast state dynamics)
        state_steps: int = 800,
        state_batch_size: int = 32,
        state_seq_len: int = 32,
        state_lr: float = 3e-4,
        # Stage B (budgeted Waypoint-1.5 PSO/ADM or legacy L1 LoRA)
        lora_steps: int = 800,
        lora_batch_size: int = 2,
        lora_grad_accum: int = 4,
        lora_seq_len: int = 12,
        lora_lr: float = 5e-6,
        adapter_lr_mult: float = 10.0,
        ema_decay: float = 0.99,
        disc_lr: float = 5e-6,
        disc_warmup_steps: int = 15,
        checkpoint_every: int = 250,
        max_wall_minutes: float = 20.0,
        latent_cache_dir: str | Path | None = None,
        wandb_project: str | None = None,
        wandb_run_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_steps = int(state_steps)
        self.state_batch_size = int(state_batch_size)
        self.state_seq_len = int(state_seq_len)
        self.state_lr = float(state_lr)

        self.lora_steps = int(lora_steps)
        self.lora_batch_size = int(lora_batch_size)
        self.lora_grad_accum = max(int(lora_grad_accum), 1)
        self.lora_seq_len = int(lora_seq_len)
        self.lora_lr = float(lora_lr)
        self.adapter_lr_mult = max(float(adapter_lr_mult), 1.0)
        self.ema_decay = max(min(float(ema_decay), 0.9999), 0.0)
        self.disc_lr = float(disc_lr)
        self.disc_warmup_steps = max(int(disc_warmup_steps), 0)
        self.checkpoint_every = max(int(checkpoint_every), 1)
        self.max_wall_seconds = float(max_wall_minutes) * 60.0
        self.latent_cache_dir = Path(latent_cache_dir) if latent_cache_dir else (self.out_dir / "latents")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.logger = MetricsLogger(
            self.out_dir,
            wandb_project=wandb_project,
            wandb_run_name=wandb_run_name,
            config={
                "base_model_id": model.config.base_model_id,
                "codec_type": model.config.codec_type,
                "env_id": model.config.env_id,
                "lora_r": model.config.lora_r,
                "train_mode": model.config.train_mode,
                "pso_beta": model.config.pso_beta,
                "adv_weight": model.config.adv_weight,
                "ema_decay": self.ema_decay,
                "state_steps": self.state_steps,
                "lora_steps": self.lora_steps,
                "lora_lr": self.lora_lr,
                "max_wall_minutes": max_wall_minutes,
            },
        )

        # Pick 1 train episode and (if present) 1 held-out val episode — NEVER fall back val -> train!
        train_eps = [i for i, m in enumerate(dataset.episodes) if m.get("split", "train") == "train"]
        val_eps = [i for i, m in enumerate(dataset.episodes) if m.get("split") == "val"]
        self.eval_train_idx: int | None = train_eps[0] if train_eps else None
        self.eval_val_idx: int | None = val_eps[0] if val_eps else None

    def _sync_state_stats(self) -> None:
        if self.model.config.state_dim <= 0:
            return
        stats = self.dataset.stats
        target_dim = self.model.config.state_dim
        s_mean = stats.get("state_mean", np.zeros(0, dtype=np.float32)).reshape(-1)
        s_std = stats.get("state_std", np.ones(0, dtype=np.float32)).reshape(-1)
        if s_mean.shape[0] < target_dim and "privileged_mean" in stats:
            s_mean = stats["privileged_mean"].reshape(-1)
            s_std = stats["privileged_std"].reshape(-1)
        if s_mean.shape[0] >= target_dim:
            mean = s_mean[:target_dim]
            std = np.maximum(s_std[:target_dim], 1e-3)
            self.model.state_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
            self.model.state_std.copy_(torch.from_numpy(std.astype(np.float32)))

    def _run_checkpoint_eval(self, step: int, *, log_step: int | None = None, save: bool = True) -> dict[str, float]:
        w_step = int(step if log_step is None else log_step)
        metrics: dict[str, float] = {}
        eval_pairs = [
            (name, idx)
            for name, idx in (("train", self.eval_train_idx), ("val", self.eval_val_idx))
            if idx is not None
        ]
        if self.model.config.codec_type != "state_only":
            state_src = "predicted" if self.model.state_dynamics is not None else "none"
            for split_name, ep_i in eval_pairs:
                ev = evaluate_waypoint_rollout(
                    self.model,
                    self.dataset,
                    ep_idx=ep_i,
                    ctx_chunks=4,
                    rollout_chunks=8,
                    state_source=state_src,
                    device=self.device,
                )
                metrics[f"eval/{split_name}_psnr_db"] = ev["psnr_db"]
                metrics[f"eval/{split_name}_l1"] = ev["l1"]
                metrics[f"eval/{split_name}_fps"] = ev["fps"]
                vid_fps = int(self.dataset.info.get("video_fps") or self.dataset.info.get("fps") or 15)
                self.logger.log_video(w_step, f"rollout/{split_name}_gt_vs_pred", ev["sbs_video"], fps=min(vid_fps, 60))
                self.logger.log_image(
                    w_step,
                    f"strips/{split_name}_gt_vs_pred",
                    ev["strip"],
                    caption=f"{split_name} lora_step={step} PSNR={ev['psnr_db']:.2f}dB FPS={ev['fps']:.1f}",
                )
        if self.model.state_dynamics is not None and self.eval_val_idx is not None:
            st_ev = evaluate_state_rollout(self.model, self.dataset, ep_idx=self.eval_val_idx, device=self.device)
            for k, v in st_ev.items():
                metrics[f"eval/val_{k}"] = v

        if metrics:
            self.logger.log_scalars(w_step, metrics)
        if save:
            ckpt_dir = self.out_dir / f"checkpoint_step{step:06d}"
            self.model.save_adapter(ckpt_dir)
            self.model.save_adapter(self.out_dir / "latest")
        return metrics

    def fit(self) -> dict[str, Any]:
        t_start = time.monotonic()
        self._sync_state_stats()
        self.model.to(self.device)
        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        if use_bf16:
            self.model.dit.to(dtype=torch.bfloat16)

        final_metrics: dict[str, float] = {}

        # --- Stage A: Native-tick FlowStateDynamics (~1-2 min) ---
        step_offset = 0
        if self.model.state_dynamics is not None and self.state_steps > 0:
            train_lengths = [
                int(m.get("length", 0))
                for m in self.dataset.episodes
                if m.get("split", "train") == "train" and int(m.get("length", 0)) >= 2
            ]
            eff_state_seq = (
                min(self.state_seq_len, max(train_lengths)) if train_lengths else self.state_seq_len
            )
            state_ds = StateSequenceDataset(
                self.dataset, split="train", seq_len=eff_state_seq, state_dim=self.model.config.state_dim
            )
            state_loader = DataLoader(state_ds, batch_size=self.state_batch_size, shuffle=True, drop_last=False)
            state_params = list(self.model.state_dynamics.parameters()) + list(
                self.model.state_action_encoder.parameters()  # type: ignore[union-attr]
            )
            opt_s = torch.optim.AdamW(state_params, lr=self.state_lr, weight_decay=1e-4)
            it_s = iter(state_loader)
            self.model.train()
            for step in range(1, self.state_steps + 1):
                if time.monotonic() - t_start > self.max_wall_seconds * 0.25:
                    break
                try:
                    batch = next(it_s)
                except StopIteration:
                    it_s = iter(state_loader)
                    batch = next(it_s)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                opt_s.zero_grad(set_to_none=True)
                loss, info = self.model.state_training_step(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(state_params, 1.0)
                opt_s.step()
                step_offset = step
                if step % 100 == 0 or step == self.state_steps:
                    self.logger.log_scalars(step, {f"stage_a/{k}": v for k, v in info.items()})

            if self.eval_val_idx is not None:
                st_eval = evaluate_state_rollout(self.model, self.dataset, ep_idx=self.eval_val_idx, device=self.device)
                if st_eval:
                    self.logger.log_scalars(step_offset, {f"stage_a/val_{k}": v for k, v in st_eval.items()})
                    final_metrics.update({f"val_{k}": v for k, v in st_eval.items()})

        # --- Stage B: Precompute frozen TAEHV latents + Budgeted Waypoint-1.5 LoRA ---
        if self.lora_steps > 0:
            precompute_latents(self.dataset, self.model.codec, self.latent_cache_dir, device=self.device)
            lat_ds = LatentChunkDataset(
                self.dataset,
                self.latent_cache_dir,
                split="train",
                seq_len=self.lora_seq_len,
                temporal_chunk=self.model.config.temporal_chunk,
                state_dim=self.model.config.state_dim,
            )
            lat_loader = DataLoader(lat_ds, batch_size=self.lora_batch_size, shuffle=True, drop_last=False)

            # Zero-shot baseline checkpoint (lora_step=0) — logs initial GT|Rollout video & strip to W&B!
            ev0 = self._run_checkpoint_eval(0, log_step=step_offset, save=False)
            final_metrics.update({f"step0_{k}": v for k, v in ev0.items()})

            # Separate LoRA vs zero-init adapters vs mouse_scale_xy (ReWorld / LingBot-World / Self-Forcing++)
            lora_dit_params: list[torch.nn.Parameter] = []
            adapter_params: list[torch.nn.Parameter] = []
            fast_scale_params: list[torch.nn.Parameter] = []
            named_stage_b: list[tuple[str, torch.nn.Parameter]] = []
            for n, p in self.model.named_parameters():
                if not p.requires_grad or n.startswith(("state_dynamics.", "state_action_encoder.")):
                    continue
                named_stage_b.append((n, p))
                if n.endswith("mouse_scale_xy"):
                    fast_scale_params.append(p)
                elif ".lora_" in n:
                    lora_dit_params.append(p)
                else:
                    adapter_params.append(p)

            lora_params = lora_dit_params + adapter_params + fast_scale_params
            n_trainable = sum(p.numel() for p in lora_params)
            train_mode = self.model.config.train_mode
            print(
                f"[vidyagym.wm] Stage B ({train_mode}) trainable params: {n_trainable:,} "
                f"(dit_lora={sum(p.numel() for p in lora_dit_params):,}, "
                f"adapters={sum(p.numel() for p in adapter_params):,})",
                file=sys.stderr,
                flush=True,
            )

            self.model.dit.gradient_checkpointing = True
            is_pso = train_mode == "pso"
            wd = 0.0 if is_pso else 1e-2
            adapter_lr = (self.lora_lr * self.adapter_lr_mult) if lora_dit_params else self.lora_lr
            param_groups: list[dict[str, Any]] = []
            if lora_dit_params:
                param_groups.append({"params": lora_dit_params, "lr": self.lora_lr, "weight_decay": wd})
            if adapter_params:
                param_groups.append({"params": adapter_params, "lr": adapter_lr, "weight_decay": wd})
            if fast_scale_params:
                param_groups.append(
                    {"params": fast_scale_params, "lr": max(adapter_lr, self.lora_lr * 10.0), "weight_decay": 0.0}
                )

            # Self-Forcing++ / ADM / WorldPlay exact optimizer: AdamW(beta1=0.0, beta2=0.999) for distilled models
            betas = (0.0, 0.999) if is_pso else (0.9, 0.95)
            opt_l = torch.optim.AdamW(param_groups, betas=betas)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_l, T_max=max(self.lora_steps, 1), eta_min=self.lora_lr * 0.1
            )
            ema = _AdapterEMA(named_stage_b, decay=self.ema_decay if is_pso else 0.0)

            # Optional ADM 3D Latent Discriminator (training-only, zero duplicate backbone VRAM!)
            disc: _LatentFeatureDiscriminator | None = None
            opt_d: torch.optim.Optimizer | None = None
            adv_target_w = float(self.model.config.adv_weight) if is_pso else 0.0
            if is_pso and adv_target_w > 0.0:
                disc = _LatentFeatureDiscriminator(self.model.config).to(self.device)
                opt_d = torch.optim.AdamW(disc.parameters(), lr=self.disc_lr, betas=(0.0, 0.99), weight_decay=0.0)
                print(
                    f"[vidyagym.wm] ADM 3D latent discriminator: {sum(p.numel() for p in disc.parameters()):,} "
                    f"training-only params on layers {disc.layer_indices} (adv_weight={adv_target_w})",
                    file=sys.stderr,
                    flush=True,
                )

            it_l = iter(lat_loader)
            self.model.train()
            last_step = 0
            for step in range(1, self.lora_steps + 1):
                if time.monotonic() - t_start > self.max_wall_seconds:
                    print(
                        f"[vidyagym.wm] Reached budget cap ({self.max_wall_seconds/60:.1f} min) at step {step-1}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    break

                # Warm up ADM discriminator before turning on generator adversarial gradient
                if disc is not None and step > self.disc_warmup_steps:
                    ramp = min(1.0, float(step - self.disc_warmup_steps) / 15.0)
                    cur_adv_w = adv_target_w * ramp
                else:
                    cur_adv_w = 0.0

                opt_l.zero_grad(set_to_none=True)
                accum_metrics: dict[str, float] = {}
                aux_for_d: list[dict[str, Tensor]] = []
                for _ in range(self.lora_grad_accum):
                    try:
                        batch = next(it_l)
                    except StopIteration:
                        it_l = iter(lat_loader)
                        batch = next(it_l)
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    with torch.autocast(
                        device_type="cuda" if self.device.startswith("cuda") else "cpu",
                        dtype=torch.bfloat16,
                        enabled=use_bf16,
                    ):
                        if is_pso:
                            loss, info, aux_d = self.model.pso_training_step(
                                batch, discriminator=disc, adv_weight=cur_adv_w
                            )
                            aux_for_d.append(aux_d)
                        else:
                            loss, info = self.model.training_step(batch)
                        (loss / self.lora_grad_accum).backward()
                    for mk, mv in info.items():
                        accum_metrics[mk] = accum_metrics.get(mk, 0.0) + float(mv) / self.lora_grad_accum

                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt_l.step()
                sched.step()
                ema.update()

                # ADM Discriminator Hinge-loss update (frozen DiT features under no_grad)
                if disc is not None and opt_d is not None and aux_for_d:
                    opt_d.zero_grad(set_to_none=True)
                    for aux_d in aux_for_d:
                        with torch.autocast(
                            device_type="cuda" if self.device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16,
                            enabled=use_bf16,
                        ):
                            loss_d, d_info = self.model.discriminator_loss(disc, aux_d)
                        (loss_d / len(aux_for_d)).backward()
                        for dk, dv in d_info.items():
                            accum_metrics[dk] = accum_metrics.get(dk, 0.0) + float(dv) / len(aux_for_d)
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_d.step()

                last_step = step
                g_step = step_offset + step

                if step % 25 == 0 or step == 1:
                    ms = self.model.action_adapter.mouse_scale_xy.detach().float().cpu().tolist()
                    log_dict: dict[str, float] = {
                        "train/loss": accum_metrics.get("loss", 0.0),
                        "train/x0_mse": accum_metrics.get("x0_mse", 0.0),
                        "train/lr": float(opt_l.param_groups[0]["lr"]),
                        "train/lora_step": float(step),
                        "train/mouse_scale_x": float(ms[0]),
                        "train/mouse_scale_y": float(ms[1]),
                    }
                    for opt_k in ("pso_loss", "pso_margin", "pso_acc", "pos_guard", "g_adv", "d_loss", "d_real", "d_fake"):
                        if opt_k in accum_metrics:
                            log_dict[f"train/{opt_k}"] = accum_metrics[opt_k]
                    self.logger.log_scalars(g_step, log_dict)

                if step % self.checkpoint_every == 0:
                    self.model.dit.gradient_checkpointing = False
                    with ema.apply_shadow():
                        ev = self._run_checkpoint_eval(step, log_step=g_step, save=True)
                    final_metrics.update(ev)
                    self.model.dit.gradient_checkpointing = True
                    self.model.train()

            self.model.dit.gradient_checkpointing = False
            with ema.apply_shadow():
                if last_step > 0 and (last_step % self.checkpoint_every != 0):
                    ev = self._run_checkpoint_eval(last_step, log_step=step_offset + last_step, save=True)
                    final_metrics.update(ev)
                elif last_step > 0:
                    self.model.save_adapter(self.out_dir / "latest")
        else:
            self.model.save_adapter(self.out_dir / "latest")

        self.logger.finish()
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "checkpoint": str(self.out_dir / "latest"),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "wall_s": round(time.monotonic() - t_start, 2),
            "metrics": final_metrics,
        }
