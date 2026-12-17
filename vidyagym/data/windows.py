"""Single shared transition & chunk window indexer for state dynamics, video chunks, and evaluation.

Canonical v2 episode convention (`T` outgoing transitions, `T + 1` observations):
  - Observations live at indices `0 .. T`: `obs[t]` is observed BEFORE `action[t]`.
  - Transitions live at indices `0 .. T - 1`: taking `action[t]` at `obs[t]` yields
    `(obs[t + 1], reward[t], terminated[t], truncated[t], valid[t], dt[t])`.

Chunk convention (`F = temporal_chunk`, e.g. 4 frames for TAEHV-1.5):
  - Chunk `k` (`k >= 0`) encodes post-action frames `[1 + k*F .. (k+1)*F]` (`F` frames),
    whose exact causing transitions are `[k*F .. (k+1)*F - 1]` (`F` transitions).
  - Consequently, `obs[k*F]` is the exact state entering chunk `k`, and stepping the `F`
    transitions `[k*F .. (k+1)*F - 1]` produces `obs[k*F + 1 .. (k+1)*F]`, matching
    `action_repeat = F` with zero off-by-one shift and zero dummy frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vidyagym.data.dataset import EpisodeData


@dataclass(frozen=True)
class StateWindow:
    """Aligned native-tick state transition window of length `L` (`state` has `L + 1` rows)."""

    state: np.ndarray       # (L + 1, D_s)
    disc: np.ndarray        # (L, N, K)
    cont: np.ndarray        # (L, N, C)
    reward: np.ndarray      # (L, N)
    terminated: np.ndarray  # (L,) bool
    truncated: np.ndarray   # (L,) bool
    done: np.ndarray        # (L,) bool (terminated | truncated)
    valid: np.ndarray       # (L,) bool
    dt: np.ndarray          # (L,) float32 seconds


@dataclass(frozen=True)
class ChunkWindow:
    """Aligned chunk window of `L` chunks (`F` frames/chunk)."""

    start_chunk: int
    n_chunks: int
    temporal_chunk: int
    frame_start: int            # first frame index in `ep.pixels` (1 + start_chunk * F)
    frame_end: int              # exclusive end frame index in `ep.pixels`
    disc: np.ndarray            # (L, N, F, K)
    cont: np.ndarray            # (L, N, F, C)
    reward: np.ndarray          # (L, N, F)
    terminated: np.ndarray      # (L, F) bool
    truncated: np.ndarray       # (L, F) bool
    valid: np.ndarray           # (L, F) bool
    dt_chunk: np.ndarray        # (L,) float32 total elapsed seconds per chunk
    state_chunk: np.ndarray | None = None  # (L, F, D_s) post-action states matching each frame
    init_state: np.ndarray | None = None   # (D_s,) state immediately before `frame_start`


def extract_global_state(
    ep: EpisodeData,
    stats: dict[str, np.ndarray] | None,
    state_dim: int,
) -> np.ndarray:
    """Build normalized global state `(T_obs, state_dim)` from observation state or privileged global state."""
    if state_dim <= 0 or not ep.has_state:
        return np.zeros((ep.n_obs, 0), dtype=np.float32)

    flat = ep.state.reshape(ep.state.shape[0], -1).astype(np.float32)
    use_priv = (flat.shape[1] == 0 or (ep.privileged.shape[-1] == state_dim and flat.shape[1] != state_dim)) and (
        ep.privileged.shape[-1] >= state_dim
    )
    if use_priv:
        raw = ep.privileged[:, 0, :state_dim].astype(np.float32)
        mean_key, std_key = "privileged_mean", "privileged_std"
    else:
        if flat.shape[1] >= state_dim:
            raw = flat[:, :state_dim]
        else:
            pad = np.zeros((flat.shape[0], state_dim - flat.shape[1]), dtype=np.float32)
            raw = np.concatenate([flat, pad], axis=1)
        mean_key, std_key = "state_mean", "state_std"

    if stats is not None and mean_key in stats and std_key in stats:
        mean = stats[mean_key].reshape(-1)
        std = stats[std_key].reshape(-1)
        if mean.shape[0] >= state_dim and std.shape[0] >= state_dim:
            raw = (raw - mean[:state_dim]) / np.maximum(std[:state_dim], 1e-3)
    return np.clip(raw, -10.0, 10.0).astype(np.float32)


def episode_dt(ep: EpisodeData, default_fps: float = 60.0) -> np.ndarray:
    """Per-transition elapsed seconds `dt[t] = t_s[t+1] - t_s[t]` with safe fallback."""
    n = ep.n_transitions
    fallback = 1.0 / max(float(default_fps), 1e-3)
    if ep.t_s is not None and ep.t_s.shape[0] >= n + 1:
        dt = np.diff(ep.t_s[: n + 1]).astype(np.float32)
        dt = np.where(np.isfinite(dt) & (dt > 1e-6), dt, fallback)
        return dt
    return np.full((n,), fallback, dtype=np.float32)


def max_state_windows(ep: EpisodeData, seq_len: int) -> int:
    """Number of valid start positions for a `seq_len`-transition state window."""
    usable = min(ep.n_transitions, max(ep.n_obs - 1, 0))
    return max(usable - int(seq_len) + 1, 0)


def slice_state_window(
    ep: EpisodeData,
    *,
    start: int,
    seq_len: int,
    state_dim: int,
    stats: dict[str, np.ndarray] | None = None,
    default_fps: float = 60.0,
) -> StateWindow:
    """Slice exact outgoing transitions `start .. start + seq_len - 1` paired with `state[start .. start + seq_len]`."""
    end = int(start) + int(seq_len)
    usable = min(ep.n_transitions, ep.n_obs - 1)
    if start < 0 or end > usable:
        raise IndexError(f"State window [{start}:{end}] out of bounds for episode with {usable} valid transitions")

    st = extract_global_state(ep, stats, state_dim)[start : end + 1]
    dt = episode_dt(ep, default_fps=default_fps)[start:end]
    term = ep.terminated[start:end].astype(np.bool_)
    trunc = ep.truncated[start:end].astype(np.bool_)
    valid = ep.valid[start:end].astype(np.bool_)
    return StateWindow(
        state=st,
        disc=ep.disc_action[start:end].astype(np.int64),
        cont=ep.cont_action[start:end].astype(np.float32),
        reward=ep.reward[start:end].astype(np.float32),
        terminated=term,
        truncated=trunc,
        done=(term | trunc),
        valid=valid,
        dt=dt,
    )


def chunk_frame_offset(ep: EpisodeData) -> int:
    """Frame index where chunk 0 begins: `1` for v2 (`obs[0]` is reset), `0` for legacy v1."""
    return 1 if ep.n_obs >= ep.n_transitions + 1 else 0


def available_chunks(ep: EpisodeData, temporal_chunk: int, *, n_video_frames: int | None = None) -> int:
    """Maximum number of complete aligned chunks available in `ep`."""
    ct = max(int(temporal_chunk), 1)
    offset = chunk_frame_offset(ep)
    n_obs = ep.n_obs if n_video_frames is None else min(ep.n_obs, int(n_video_frames))
    obs_chunks = max(n_obs - offset, 0) // ct
    if offset == 1:
        # Chunk k covers obs[1 + k*F .. (k+1)*F], produced by transitions[k*F .. (k+1)*F - 1]
        trans_chunks = ep.n_transitions // ct
    else:
        # Legacy v1 (no terminal obs[T]): chunk k covers obs[k*F .. (k+1)*F - 1]
        trans_chunks = max(ep.n_transitions - 1, 0) // ct
    return min(obs_chunks, trans_chunks)


def slice_chunk_window(
    ep: EpisodeData,
    *,
    start_chunk: int,
    n_chunks: int,
    temporal_chunk: int,
    state_dim: int = 0,
    stats: dict[str, np.ndarray] | None = None,
    default_fps: float = 60.0,
) -> ChunkWindow:
    """Slice `n_chunks` aligned chunks starting at `start_chunk`.

    For v2 episodes (`offset = 1`):
      - Chunk `k` frames: `obs[1 + k*F .. (k+1)*F]`
      - Chunk `k` transitions: `trans[k*F .. (k+1)*F - 1]` (exact causing actions & resulting rewards)
      - `init_state`: `state[start_chunk * F]` (state immediately before chunk `start_chunk`)
    """
    ct = max(int(temporal_chunk), 1)
    offset = chunk_frame_offset(ep)
    total = available_chunks(ep, ct)
    if start_chunk < 0 or start_chunk + n_chunks > total:
        raise IndexError(
            f"Chunk window [{start_chunk}:{start_chunk + n_chunks}] out of bounds for {total} available chunks"
        )

    t_start = start_chunk * ct
    t_end = (start_chunk + n_chunks) * ct
    f_start = offset + t_start
    f_end = offset + t_end

    # Legacy v1 has obs[0..T-1]; transition producing frame f (f>=1) is trans[f-1].
    if offset == 1:
        disc_raw = ep.disc_action[t_start:t_end]
        cont_raw = ep.cont_action[t_start:t_end]
        rew_raw = ep.reward[t_start:t_end]
        term_raw = ep.terminated[t_start:t_end]
        trunc_raw = ep.truncated[t_start:t_end]
        val_raw = ep.valid[t_start:t_end]
        dt_raw = episode_dt(ep, default_fps=default_fps)[t_start:t_end]
    else:
        # Incoming transition for frame f is trans[f - 1] (frame 0 has masked dummy transition)
        n_frames = f_end - f_start
        src_idx = np.clip(np.arange(f_start, f_end) - 1, 0, max(ep.n_transitions - 1, 0))
        has_prev = np.arange(f_start, f_end) > 0
        disc_raw = np.where(has_prev[:, None, None], ep.disc_action[src_idx], 0)
        cont_raw = np.where(has_prev[:, None, None], ep.cont_action[src_idx], 0.0)
        rew_raw = np.where(has_prev[:, None], ep.reward[src_idx], 0.0)
        term_raw = np.where(has_prev, ep.terminated[src_idx], False)
        trunc_raw = np.where(has_prev, ep.truncated[src_idx], False)
        val_raw = np.where(has_prev, ep.valid[src_idx], False)
        dt_all = episode_dt(ep, default_fps=default_fps)
        dt_raw = dt_all[src_idx]
        assert disc_raw.shape[0] == n_frames

    n_agents = disc_raw.shape[1]
    k_dim = disc_raw.shape[2]
    c_dim = cont_raw.shape[2]

    # Reshape (L*F, N, D) -> (L, N, F, D)
    disc = disc_raw.reshape(n_chunks, ct, n_agents, k_dim).transpose(0, 2, 1, 3).astype(np.int64)
    cont = cont_raw.reshape(n_chunks, ct, n_agents, c_dim).transpose(0, 2, 1, 3).astype(np.float32)
    rew = rew_raw.reshape(n_chunks, ct, n_agents).transpose(0, 2, 1).astype(np.float32)
    term = term_raw.reshape(n_chunks, ct).astype(np.bool_)
    trunc = trunc_raw.reshape(n_chunks, ct).astype(np.bool_)
    valid = val_raw.reshape(n_chunks, ct).astype(np.bool_)
    dt_chunk = dt_raw.reshape(n_chunks, ct).sum(axis=1).astype(np.float32)

    state_chunk: np.ndarray | None = None
    init_state: np.ndarray | None = None
    if state_dim > 0 and ep.has_state:
        st_all = extract_global_state(ep, stats, state_dim)
        state_chunk = st_all[f_start:f_end].reshape(n_chunks, ct, state_dim).astype(np.float32)
        init_idx = max(f_start - 1, 0)
        init_state = st_all[init_idx].astype(np.float32)

    return ChunkWindow(
        start_chunk=start_chunk,
        n_chunks=n_chunks,
        temporal_chunk=ct,
        frame_start=f_start,
        frame_end=f_end,
        disc=disc,
        cont=cont,
        reward=rew,
        terminated=term,
        truncated=trunc,
        valid=valid,
        dt_chunk=dt_chunk,
        state_chunk=state_chunk,
        init_state=init_state,
    )


__all__ = [
    "ChunkWindow",
    "StateWindow",
    "available_chunks",
    "chunk_frame_offset",
    "episode_dt",
    "extract_global_state",
    "max_state_windows",
    "slice_chunk_window",
    "slice_state_window",
]
