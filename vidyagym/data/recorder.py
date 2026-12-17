"""Streaming O(1)-RAM episode recorder writing H.264 MP4 videos + Parquet/NPZ step tables."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.data.codec import ActionCodec, _flatten_numeric


@dataclass(frozen=True)
class RecordedStep:
    """Borrowed pre/post-step values for a synchronous, read-only descriptor."""

    obs: Any
    info: dict
    action: Any
    next_obs: Any
    next_info: dict
    reward: Any
    terminated: bool
    truncated: bool


def parse_hw(size: str | tuple[int, int] | None) -> tuple[int, int] | None:
    """Parse '640x360' (WxH) or (H, W) tuple into (H, W)."""
    if size is None:
        return None
    if isinstance(size, tuple):
        return int(size[0]), int(size[1])
    parts = str(size).lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected 'WxH' string like '640x360', got {size!r}")
    w, h = int(parts[0]), int(parts[1])
    return h, w


def resize_rgb_hw(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Fast deterministic bilinear-free/nearest resize of uint8 (H, W, 3) -> (Ht, Wt, 3)."""
    h, w = rgb.shape[:2]
    ht, wt = target_hw
    if h == ht and w == wt:
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    ys = np.linspace(0, h - 1, ht).astype(np.int64)
    xs = np.linspace(0, w - 1, wt).astype(np.int64)
    return np.ascontiguousarray(rgb[np.ix_(ys, xs)][..., :3], dtype=np.uint8)


def split_agent_observations(
    obs: Any,
    info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, np.ndarray | None], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Normalize 1-agent or N-agent observation + info into per-agent (pixels, state, privileged)."""
    info = info or {}
    if (
        isinstance(obs, Mapping)
        and obs
        and "pixels" not in obs
        and "state" not in obs
        and all(isinstance(v, Mapping) for v in obs.values())
    ):
        agent_ids = sorted(str(k) for k in obs.keys())
        obs_map: dict[str, Any] = {str(k): v for k, v in obs.items()}
    else:
        agent_ids = ["agent_0"]
        obs_map = {"agent_0": obs}

    pixels_out: dict[str, np.ndarray | None] = {}
    state_out: dict[str, np.ndarray] = {}
    priv_out: dict[str, np.ndarray] = {}

    for aid in agent_ids:
        a_obs = obs_map[aid]
        px: np.ndarray | None = None
        st_vals: list[float] = []
        if isinstance(a_obs, Mapping):
            raw_px = a_obs.get("pixels")
            if isinstance(raw_px, np.ndarray) and raw_px.ndim == 3 and raw_px.size > 0:
                px = np.ascontiguousarray(raw_px[..., :3], dtype=np.uint8)
            if "state" in a_obs:
                _flatten_numeric(a_obs["state"], st_vals)
            else:
                for k in sorted(a_obs.keys(), key=str):
                    if k not in ("pixels", "text"):
                        _flatten_numeric(a_obs[k], st_vals)
        else:
            _flatten_numeric(a_obs, st_vals)
        pixels_out[aid] = px
        state_out[aid] = np.asarray(st_vals, dtype=np.float32)

        a_info = info.get(aid) if isinstance(info.get(aid), Mapping) else info
        if "privileged" not in a_info and isinstance(a_info.get("reset"), Mapping):
            a_info = a_info["reset"]
        priv_raw = a_info.get("privileged") if isinstance(a_info, Mapping) else None
        priv_vals: list[float] = []
        if priv_raw is not None:
            _flatten_numeric(priv_raw, priv_vals)
        priv_out[aid] = np.asarray(priv_vals, dtype=np.float32)

    return agent_ids, pixels_out, state_out, priv_out


class _FfmpegVideoPipe:
    """Streams raw uint8 RGB frames into an H.264 MP4 file in O(1) RAM."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 10, crf: int = 18) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("`ffmpeg` is required for streaming MP4 recording but was not found in PATH")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for yuv420p compatibility
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.path = path
        self.frames_written = 0
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(max(int(fps), 1)),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("Video pipe already closed")
        frame = resize_rgb_hw(rgb, (self.height, self.width))
        self._proc.stdin.write(frame.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.flush()
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
            self._proc.stdin = None
        _, stderr = self._proc.communicate()
        if self._proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err}")


@dataclass
class EpisodeRecordMeta:
    episode_idx: int
    seed: int | None
    policy_tag: str
    split: str
    length: int
    total_return: float
    success: bool
    agent_ids: list[str]
    has_video: bool
    data_file: str
    video_files: dict[str, str]
    schema_version: int = 2
    n_obs: int = 0
    has_state: bool = False
    has_reward: bool = True
    measured_fps: float | None = None
    frame_hw: list[int] | None = None
    speed: float = 1.0
    wall_duration_s: float | None = None
    achieved_speed: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_idx": self.episode_idx,
            "seed": self.seed,
            "policy_tag": self.policy_tag,
            "split": self.split,
            "length": self.length,
            "n_obs": self.n_obs or (self.length + 1),
            "total_return": self.total_return,
            "success": self.success,
            "agent_ids": self.agent_ids,
            "has_video": self.has_video,
            "has_state": self.has_state,
            "has_reward": self.has_reward,
            "measured_fps": self.measured_fps,
            "frame_hw": self.frame_hw,
            "speed": self.speed,
            "wall_duration_s": self.wall_duration_s,
            "achieved_speed": self.achieved_speed,
            "data_file": self.data_file,
            "video_files": self.video_files,
        }


def _extract_sim_t(info: dict[str, Any] | None) -> float | None:
    if isinstance(info, Mapping):
        common = info.get("__common__", info)
        if isinstance(common, Mapping):
            for key in ("sim_t", "game_time", "sim_time"):
                val = common.get(key)
                if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                    f = float(val)
                    if np.isfinite(f):
                        return f
    return None


def _extract_tick(info: dict[str, Any] | None, fallback: int) -> int:
    if isinstance(info, Mapping):
        common = info.get("__common__", info)
        if isinstance(common, Mapping) and common.get("tick") is not None:
            try:
                return int(common["tick"])
            except (TypeError, ValueError):
                pass
    return int(fallback)


class VideoEpisodeRecorder:
    """Streams one contiguous v2 episode into `videos/ep_XXXXXX_<aid>.mp4` + `data/ep_XXXXXX.npz|.parquet`.

    Canonical v2 convention (`T` outgoing transitions, `T + 1` observations):
      - `obs[0 .. T]` (pixels, state, privileged, t_s, tick) includes the final post-`done` observation.
      - `trans[0 .. T-1]` (disc_action, cont_action, reward, terminated, truncated, valid):
        taking `action[t]` at `obs[t]` produces `(obs[t+1], reward[t], terminated[t], truncated[t])`.
    """

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        episode_idx: int,
        *,
        fps: int = 10,
        frame_hw: tuple[int, int] | None = None,
        crf: int = 18,
        record_video: bool = True,
        prefer_parquet: bool = False,
    ) -> None:
        self.root = Path(root_dir)
        self.episode_idx = int(episode_idx)
        self.fps = int(fps)
        self.frame_hw = frame_hw
        self.crf = int(crf)
        self.record_video = bool(record_video)
        self.prefer_parquet = bool(prefer_parquet)

        self._agent_ids: list[str] | None = None
        self._pipes: dict[str, _FfmpegVideoPipe] = {}
        self._video_rel: dict[str, str] = {}
        self._states: list[np.ndarray] = []
        self._privileged: list[np.ndarray] = []
        self._t_s: list[float] = []
        self._wall_t_s: list[float] = []
        self._ticks: list[int] = []
        self._disc_actions: list[np.ndarray] = []
        self._cont_actions: list[np.ndarray] = []
        self._rewards: list[np.ndarray] = []
        self._terminated: list[bool] = []
        self._truncated: list[bool] = []
        self._valid: list[bool] = []
        self._actual_hw: tuple[int, int] | None = None
        self._has_state: bool = False
        self._has_terminal_obs: bool = False

    def _record_observation(
        self,
        *,
        agent_ids: list[str],
        pixels: dict[str, np.ndarray | None],
        state: dict[str, np.ndarray],
        privileged: dict[str, np.ndarray],
        t_s: float,
        wall_t_s: float | None = None,
        tick: int,
    ) -> None:
        if self._agent_ids is None:
            self._agent_ids = list(agent_ids)
        elif self._agent_ids != list(agent_ids):
            raise ValueError("Agent layout changed during recording")
        aids = self._agent_ids

        if self.record_video:
            for aid in aids:
                px = pixels.get(aid)
                if px is None:
                    continue
                if aid not in self._pipes:
                    h, w = self.frame_hw if self.frame_hw is not None else px.shape[:2]
                    rel = f"videos/ep_{self.episode_idx:06d}_{aid}.mp4"
                    pipe = _FfmpegVideoPipe(self.root / rel, width=w, height=h, fps=self.fps, crf=self.crf)
                    self._pipes[aid] = pipe
                    self._video_rel[aid] = rel
                    self._actual_hw = (pipe.height, pipe.width)
                self._pipes[aid].write(px)

        max_st = max((int(state[a].shape[0]) for a in aids), default=0)
        if max_st > 0:
            self._has_state = True
            s_arr = np.zeros((len(aids), max_st), dtype=np.float32)
            for i, a in enumerate(aids):
                if state[a].shape[0] > 0:
                    s_arr[i, : state[a].shape[0]] = state[a]
            self._states.append(s_arr)
        else:
            self._states.append(np.zeros((len(aids), 0), dtype=np.float32))

        max_priv = max((int(privileged[a].shape[0]) for a in aids), default=0)
        if max_priv > 0:
            self._has_state = True
            p_arr = np.zeros((len(aids), max_priv), dtype=np.float32)
            for i, a in enumerate(aids):
                if privileged[a].shape[0] > 0:
                    p_arr[i, : privileged[a].shape[0]] = privileged[a]
            self._privileged.append(p_arr)
        else:
            self._privileged.append(np.zeros((len(aids), 0), dtype=np.float32))

        self._t_s.append(float(t_s))
        self._wall_t_s.append(float(t_s if wall_t_s is None else wall_t_s))
        self._ticks.append(int(tick))

    def append(
        self,
        *,
        agent_ids: list[str],
        pixels: dict[str, np.ndarray | None],
        state: dict[str, np.ndarray],
        privileged: dict[str, np.ndarray],
        disc_action: dict[str, np.ndarray],
        cont_action: dict[str, np.ndarray],
        reward: dict[str, float],
        done: bool = False,
        terminated: bool | None = None,
        truncated: bool | None = None,
        valid: bool = True,
        t_s: float = 0.0,
        wall_t_s: float | None = None,
        tick: int = 0,
    ) -> None:
        self._record_observation(
            agent_ids=agent_ids,
            pixels=pixels,
            state=state,
            privileged=privileged,
            t_s=t_s,
            wall_t_s=wall_t_s,
            tick=tick,
        )
        assert self._agent_ids is not None
        aids = self._agent_ids
        term_flag = bool(done) if terminated is None else bool(terminated)
        trunc_flag = False if truncated is None else bool(truncated)
        self._disc_actions.append(np.stack([disc_action[a] for a in aids], axis=0).astype(np.int64))
        self._cont_actions.append(np.stack([cont_action[a] for a in aids], axis=0).astype(np.float32))
        self._rewards.append(np.asarray([float(reward.get(a, 0.0)) for a in aids], dtype=np.float32))
        self._terminated.append(term_flag)
        self._truncated.append(trunc_flag)
        self._valid.append(bool(valid))

    def append_final_observation(
        self,
        *,
        agent_ids: list[str],
        pixels: dict[str, np.ndarray | None],
        state: dict[str, np.ndarray],
        privileged: dict[str, np.ndarray],
        t_s: float = 0.0,
        wall_t_s: float | None = None,
        tick: int = 0,
    ) -> None:
        """Append the `(T + 1)`-th observation resulting from the final action `a[T - 1]`."""
        if not self._disc_actions or self._has_terminal_obs:
            return
        self._record_observation(
            agent_ids=agent_ids,
            pixels=pixels,
            state=state,
            privileged=privileged,
            t_s=t_s,
            wall_t_s=wall_t_s,
            tick=tick,
        )
        self._has_terminal_obs = True

    def abort(self):
        for pipe in self._pipes.values():
            pipe.close()
        self._pipes.clear()

    def close(
        self,
        *,
        seed: int | None = None,
        policy_tag: str = "unknown",
        split: str = "train",
        success: bool = False,
        speed: float = 1.0,
        commit: Callable[[EpisodeRecordMeta], None] | None = None,
    ) -> EpisodeRecordMeta | None:
        video_counts = {aid: pipe.frames_written for aid, pipe in self._pipes.items()}
        for pipe in self._pipes.values():
            pipe.close()
        self._pipes.clear()

        if not self._disc_actions or self._agent_ids is None:
            return None
        if commit is not None and self.record_video and any(
            video_counts.get(aid, 0) != len(self._states) for aid in self._agent_ids
        ):
            raise ValueError("Missing RGB observation; use record_video=False for state-only collection")

        def _stack_pad_last(items: list[np.ndarray]) -> np.ndarray:
            max_d = max((int(a.shape[-1]) for a in items), default=0)
            if all(int(a.shape[-1]) == max_d for a in items):
                return np.stack(items, axis=0)
            padded = [
                np.pad(a, ((0, 0), (0, max_d - int(a.shape[-1]))), mode="constant")
                if int(a.shape[-1]) < max_d
                else a
                for a in items
            ]
            return np.stack(padded, axis=0)

        states = _stack_pad_last(self._states)               # (T+1, N, D_s)
        privileged = _stack_pad_last(self._privileged)       # (T+1, N, D_p)
        t_s = np.asarray(self._t_s, dtype=np.float64)        # (T+1,)
        wall_t_s = np.asarray(self._wall_t_s, dtype=np.float64)  # (T+1,)
        ticks = np.asarray(self._ticks, dtype=np.int64)      # (T+1,)
        disc_actions = np.stack(self._disc_actions, axis=0)  # (T, N, K)
        cont_actions = np.stack(self._cont_actions, axis=0)  # (T, N, C)
        rewards = np.stack(self._rewards, axis=0)            # (T, N)
        terminated = np.asarray(self._terminated, dtype=np.bool_)  # (T,)
        truncated = np.asarray(self._truncated, dtype=np.bool_)    # (T,)
        dones = terminated | truncated
        valid = np.asarray(self._valid, dtype=np.bool_)            # (T,)
        if states.shape[0] <= disc_actions.shape[0]:
            # Final observation missing: mask last transition target rather than inventing one
            valid[-1] = False

        measured_fps: float | None = None
        wall_duration_s: float | None = None
        achieved_speed: float | None = None
        if t_s.shape[0] >= 2:
            span = float(t_s[-1] - t_s[0])
            if span > 1e-6:
                measured_fps = round(float(t_s.shape[0] - 1) / span, 3)
            if wall_t_s.shape[0] == t_s.shape[0]:
                wall_span = float(wall_t_s[-1] - wall_t_s[0])
                if wall_span > 1e-6:
                    wall_duration_s = round(wall_span, 4)
                    achieved_speed = round(span / wall_span, 3)

        data_dir = self.root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        rel_data = self._write_step_table(
            data_dir,
            states=states,
            privileged=privileged,
            t_s=t_s,
            wall_t_s=wall_t_s,
            ticks=ticks,
            disc_actions=disc_actions,
            cont_actions=cont_actions,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            dones=dones,
            valid=valid,
        )

        meta = EpisodeRecordMeta(
            episode_idx=self.episode_idx,
            seed=seed,
            policy_tag=policy_tag,
            split=split,
            length=int(disc_actions.shape[0]),
            n_obs=int(states.shape[0]),
            total_return=float(rewards[:, 0].sum()),
            success=bool(success),
            agent_ids=list(self._agent_ids),
            has_video=bool(self._video_rel),
            has_state=bool(self._has_state),
            has_reward=True,
            measured_fps=measured_fps,
            frame_hw=list(self._actual_hw) if self._actual_hw is not None else None,
            speed=float(speed),
            wall_duration_s=wall_duration_s,
            achieved_speed=achieved_speed,
            data_file=rel_data,
            video_files=dict(self._video_rel),
        )
        if commit is not None:
            commit(meta)
            return meta
        meta_dir = self.root / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        with (meta_dir / "episodes.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta.to_dict()) + "\n")
        return meta

    def _write_step_table(
        self,
        data_dir: Path,
        *,
        states: np.ndarray,
        privileged: np.ndarray,
        t_s: np.ndarray,
        wall_t_s: np.ndarray,
        ticks: np.ndarray,
        disc_actions: np.ndarray,
        cont_actions: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        dones: np.ndarray,
        valid: np.ndarray,
    ) -> str:
        if self.prefer_parquet:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                n_obs = states.shape[0]
                n_trans = disc_actions.shape[0]
                pad = max(n_obs - n_trans, 0)

                def _pad_rows(arr: np.ndarray) -> list[Any]:
                    rows = [arr[i].tolist() for i in range(n_trans)]
                    if pad > 0:
                        zero = np.zeros_like(arr[0]).tolist()
                        rows.extend([zero] * pad)
                    return rows

                def _pad_bool(arr: np.ndarray) -> list[bool]:
                    return arr.tolist() + [False] * pad

                table = pa.table(
                    {
                        "frame_idx": pa.array(np.arange(n_obs, dtype=np.int64)),
                        "t_s": pa.array(t_s.tolist(), type=pa.float64()),
                        "wall_t_s": pa.array(wall_t_s.tolist(), type=pa.float64()),
                        "tick": pa.array(ticks.tolist(), type=pa.int64()),
                        "state": pa.array([states[i].tolist() for i in range(n_obs)]),
                        "privileged": pa.array([privileged[i].tolist() for i in range(n_obs)]),
                        "disc_action": pa.array(_pad_rows(disc_actions)),
                        "cont_action": pa.array(_pad_rows(cont_actions)),
                        "reward": pa.array(_pad_rows(rewards)),
                        "terminated": pa.array(_pad_bool(terminated), type=pa.bool_()),
                        "truncated": pa.array(_pad_bool(truncated), type=pa.bool_()),
                        "done": pa.array(_pad_bool(dones), type=pa.bool_()),
                        "valid": pa.array(_pad_bool(valid), type=pa.bool_()),
                    }
                )
                rel = f"data/ep_{self.episode_idx:06d}.parquet"
                pq.write_table(table, self.root / rel, compression="zstd")
                return rel
            except ImportError:
                pass

        rel = f"data/ep_{self.episode_idx:06d}.npz"
        np.savez_compressed(
            self.root / rel,
            schema_version=np.asarray(2, dtype=np.int64),
            state=states,
            privileged=privileged,
            t_s=t_s,
            wall_t_s=wall_t_s,
            tick=ticks,
            disc_action=disc_actions,
            cont_action=cont_actions,
            reward=rewards,
            terminated=terminated,
            truncated=truncated,
            done=dones,
            valid=valid,
        )
        return rel

    @property
    def actual_hw(self) -> tuple[int, int] | None:
        return self._actual_hw


class RecordVideo(gym.Wrapper):
    """Drop-in Gymnasium wrapper that streams episodes into a `VidyaDataset` directory in O(1) RAM."""

    def __init__(
        self,
        env: gym.Env,
        directory: str | os.PathLike[str],
        *,
        fps: int = 10,
        frame_hw: tuple[int, int] | str | None = (360, 640),
        policy_tag: str = "custom",
        split: str = "train",
        record_video: bool = True,
        reset_skip_frames: int = 0,
        start_episode_idx: int = 0,
        describe: Callable[[RecordedStep], Mapping] | None = None,
    ) -> None:
        super().__init__(env)
        self.directory = Path(directory)
        self.fps = int(fps)
        self.frame_hw = parse_hw(frame_hw)
        self.policy_tag = policy_tag
        self.split = split
        self.record_video = bool(record_video)
        self.reset_skip_frames = max(int(reset_skip_frames), 0)

        self._multi_agent = isinstance(env.action_space, gym.spaces.Dict) and bool(
            getattr(env.unwrapped, "agent_ids", None)
            or (
                isinstance(env.observation_space, gym.spaces.Dict)
                and "pixels" not in env.observation_space.spaces
                and "state" not in env.observation_space.spaces
                and all(
                    isinstance(v, gym.spaces.Space)
                    for v in env.action_space.spaces.values()
                )
                and set(env.action_space.spaces.keys()) == set(env.observation_space.spaces.keys())
            )
        )
        single_space = (
            next(iter(env.action_space.spaces.values()))
            if self._multi_agent and isinstance(env.action_space, gym.spaces.Dict)
            else env.action_space
        )
        self.codec = ActionCodec(single_space)
        self._next_ep_idx = int(start_episode_idx)
        self._recorder: VideoEpisodeRecorder | None = None
        self._prev_obs: Any = None
        self._prev_info: dict[str, Any] = {}
        self._prev_t_s: float = 0.0
        self._prev_wall_t_s: float = 0.0
        self._sim_t0: float | None = None
        self._active_speed: float = 1.0
        self._prev_tick: int = 0
        self._ep_t0: float = 0.0
        self._seed: int | None = None
        self._step_in_ep = 0
        self.saved_episodes: list[EpisodeRecordMeta] = []
        self.describe = describe
        self.descriptors: list[dict] = []
        self._episode_dir = self.directory
        self._commit = None

    def _resolve_speed(self, options: dict[str, Any] | None) -> float:
        if isinstance(options, Mapping) and options.get("speed") is not None:
            return float(options["speed"])
        tcfg = getattr(self.env.unwrapped, "timing_config", None)
        if tcfg is not None and getattr(tcfg, "speed", None) is not None:
            return float(tcfg.speed)
        return 1.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._finish_episode(success=False)
        obs, info = self.env.reset(seed=seed, options=options)
        self._active_policy, self._active_split = self.policy_tag, self.split
        self._active_speed = self._resolve_speed(options)
        self.descriptors = []
        self._seed = seed
        self._ep_t0 = time.monotonic()
        self._prev_obs = obs
        self._prev_info = info if isinstance(info, dict) else {}
        self._sim_t0 = _extract_sim_t(self._prev_info)
        self._prev_t_s = 0.0
        self._prev_wall_t_s = 0.0
        self._prev_tick = _extract_tick(self._prev_info, 0)
        self._step_in_ep = 0
        self._recorder = VideoEpisodeRecorder(
            self._episode_dir,
            self._next_ep_idx,
            fps=self.fps,
            frame_hw=self.frame_hw,
            record_video=self.record_video,
        )
        self._next_ep_idx += 1
        return obs, info

    def step(self, action: Any):
        obs_next, reward, terminated, truncated, info = self.env.step(action)
        wall_now = time.monotonic() - self._ep_t0
        info_dict = info if isinstance(info, dict) else {}
        sim_raw = _extract_sim_t(info_dict)
        if sim_raw is not None and self._sim_t0 is not None and sim_raw > self._sim_t0:
            t_now = sim_raw - self._sim_t0
        else:
            t_now = wall_now * self._active_speed
        term_all = (
            bool(terminated.get("__all__", any(terminated.values())))
            if isinstance(terminated, Mapping)
            else bool(terminated)
        )
        trunc_all = (
            bool(truncated.get("__all__", any(truncated.values())))
            if isinstance(truncated, Mapping)
            else bool(truncated)
        )
        done = term_all or trunc_all

        if self._recorder is not None and self._prev_obs is not None:
            if self._step_in_ep >= self.reset_skip_frames:
                if self.describe is not None:
                    step = RecordedStep(self._prev_obs, self._prev_info, action, obs_next,
                                        info_dict, reward, term_all, trunc_all)
                    values = dict(self.describe(step))
                    if any(not isinstance(k, str) or not isinstance(v, (str, bool, int, float, type(None)))
                           for k, v in values.items()):
                        raise ValueError("Descriptors must map names to JSON scalars")
                    json.dumps(values, allow_nan=False)
                    self.descriptors.append(values)
                aids, px, st, priv = split_agent_observations(self._prev_obs, self._prev_info)
                disc_map: dict[str, np.ndarray] = {}
                cont_map: dict[str, np.ndarray] = {}
                rew_map: dict[str, float] = {}
                for aid in aids:
                    a_act = action[aid] if self._multi_agent and isinstance(action, Mapping) else action
                    d_a, c_a = self.codec.encode(a_act)
                    disc_map[aid] = d_a
                    cont_map[aid] = c_a
                    if isinstance(reward, Mapping):
                        rew_map[aid] = float(reward.get(aid, 0.0))
                    else:
                        rew_map[aid] = float(reward)
                self._recorder.append(
                    agent_ids=aids,
                    pixels=px,
                    state=st,
                    privileged=priv,
                    disc_action=disc_map,
                    cont_action=cont_map,
                    reward=rew_map,
                    done=done,
                    terminated=term_all,
                    truncated=trunc_all,
                    t_s=self._prev_t_s,
                    wall_t_s=self._prev_wall_t_s,
                    tick=self._prev_tick,
                )

        self._prev_obs = obs_next
        self._prev_info = info_dict
        self._prev_t_s = t_now
        self._prev_wall_t_s = wall_now
        self._step_in_ep += 1
        self._prev_tick = _extract_tick(info_dict, self._step_in_ep)

        if done:
            common = info_dict.get("__common__", info_dict)
            raw_success = common.get("success", False) if isinstance(common, Mapping) else False
            success = any(bool(v) for v in raw_success.values()) if isinstance(raw_success, Mapping) else bool(raw_success)
            self._finish_episode(success=success)

        return obs_next, reward, terminated, truncated, info

    def _finish_episode(self, *, success: bool) -> None:
        if self._recorder is None:
            return
        if self._prev_obs is not None:
            aids, px, st, priv = split_agent_observations(self._prev_obs, self._prev_info)
            self._recorder.append_final_observation(
                agent_ids=aids,
                pixels=px,
                state=st,
                privileged=priv,
                t_s=self._prev_t_s,
                wall_t_s=self._prev_wall_t_s,
                tick=self._prev_tick,
            )
        meta = self._recorder.close(
            seed=self._seed,
            policy_tag=self._active_policy,
            split=self._active_split,
            success=success,
            speed=self._active_speed,
            commit=self._commit,
        )
        if meta is not None:
            self.saved_episodes.append(meta)
        self._recorder = None

    def close(self) -> None:
        self._finish_episode(success=False)
        super().close()
