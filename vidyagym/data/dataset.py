"""HuggingFace-Datasets-compatible VidyaDataset over streaming MP4 + Parquet/NPZ episode shards."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EpisodeData:
    episode_idx: int
    seed: int | None
    policy_tag: str
    split: str
    agent_ids: list[str]
    state: np.ndarray        # float32 (T_obs, N, D_s)  (T_obs == T + 1 in v2, T in legacy v1)
    privileged: np.ndarray   # float32 (T_obs, N, D_p)
    disc_action: np.ndarray  # int64   (T, N, K)
    cont_action: np.ndarray  # float32 (T, N, C)
    reward: np.ndarray       # float32 (T, N)
    done: np.ndarray         # bool    (T,)
    pixels: np.ndarray | None = None      # uint8 (T_obs, V, H, W, 3) when loaded
    terminated: np.ndarray | None = None  # bool (T,)
    truncated: np.ndarray | None = None   # bool (T,)
    valid: np.ndarray | None = None       # bool (T,)
    t_s: np.ndarray | None = None         # float64 (T_obs,)
    wall_t_s: np.ndarray | None = None    # float64 (T_obs,)
    tick: np.ndarray | None = None        # int64 (T_obs,)
    schema_version: int = 2
    has_state: bool = True
    has_reward: bool = True

    def __post_init__(self) -> None:
        t = int(self.disc_action.shape[0])
        if self.terminated is None:
            self.terminated = self.done.astype(np.bool_)
        if self.truncated is None:
            self.truncated = np.zeros((t,), dtype=np.bool_)
        if self.valid is None:
            v = np.ones((t,), dtype=np.bool_)
            if self.state.shape[0] <= t and t > 0:
                v[-1] = False
            self.valid = v

    @property
    def n_obs(self) -> int:
        return int(self.state.shape[0])

    @property
    def n_transitions(self) -> int:
        return int(self.disc_action.shape[0])


def decode_mp4_frames(path: Path, target_hw: tuple[int, int] | None = None) -> np.ndarray:
    """Decode an H.264 MP4 file to uint8 (T, H, W, 3) using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise RuntimeError("`ffmpeg` and `ffprobe` are required to decode MP4 episodes")

    if target_hw is None:
        probe = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        w_str, h_str = probe.stdout.strip().split("x")
        width, height = int(w_str), int(h_str)
    else:
        height, width = int(target_hw[0]), int(target_hw[1])

    vf_args = ["-vf", f"scale={width}:{height}"] if target_hw is not None else []
    proc = subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-i",
            str(path),
            *vf_args,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = height * width * 3
    raw = proc.stdout
    n_frames = len(raw) // frame_bytes
    return np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width, 3).copy()


def _read_step_table(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(path)
        cols = set(tbl.column_names)
        out: dict[str, np.ndarray] = {
            "state": np.asarray(tbl["state"].to_pylist(), dtype=np.float32),
            "privileged": np.asarray(tbl["privileged"].to_pylist(), dtype=np.float32),
            "disc_action": np.asarray(tbl["disc_action"].to_pylist(), dtype=np.int64),
            "cont_action": np.asarray(tbl["cont_action"].to_pylist(), dtype=np.float32),
            "reward": np.asarray(tbl["reward"].to_pylist(), dtype=np.float32),
            "done": np.asarray(tbl["done"].to_pylist(), dtype=np.bool_),
        }
        if "terminated" in cols:
            out["terminated"] = np.asarray(tbl["terminated"].to_pylist(), dtype=np.bool_)
        if "truncated" in cols:
            out["truncated"] = np.asarray(tbl["truncated"].to_pylist(), dtype=np.bool_)
        if "valid" in cols:
            out["valid"] = np.asarray(tbl["valid"].to_pylist(), dtype=np.bool_)
        if "t_s" in cols:
            out["t_s"] = np.asarray(tbl["t_s"].to_pylist(), dtype=np.float64)
        if "wall_t_s" in cols:
            out["wall_t_s"] = np.asarray(tbl["wall_t_s"].to_pylist(), dtype=np.float64)
        if "tick" in cols:
            out["tick"] = np.asarray(tbl["tick"].to_pylist(), dtype=np.int64)
        return out
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


class _Moments:
    """Merge per-episode moments without retaining other episodes in RAM."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def update(self, values):
        if not values.size:
            return
        values = np.asarray(values, dtype=np.float64)
        mean = values.mean(axis=0)
        m2 = ((values - mean) ** 2).sum(axis=0)
        n = len(values)
        if self.count:
            if mean.shape != self.mean.shape:
                raise ValueError("Inconsistent feature dimensions")
            delta = mean - self.mean
            self.mean += delta * (n / (self.count + n))
            self.m2 += m2 + delta**2 * (self.count * n / (self.count + n))
        else:
            self.mean, self.m2 = mean, m2
        self.count += n

    def stats(self, width=0):
        if not self.count:
            return np.zeros(width, np.float32), np.ones(width, np.float32)
        return self.mean.astype(np.float32), np.maximum(np.sqrt(self.m2 / self.count), 1e-3).astype(np.float32)


class VidyaDataset:
    """Appendable, HF-Datasets-compatible trajectory store shared by BC, PPO, and World Models."""

    def __init__(self, root_dir: str | os.PathLike[str], *, split: str | None = None) -> None:
        self.root = Path(root_dir)
        self.split = split
        self._info: dict[str, Any] = {}
        self._episodes: list[dict[str, Any]] = []
        self._stats: dict[str, np.ndarray] | None = None
        self._readonly = False
        self.reload()

    def reload(self) -> None:
        info_path = self.root / "meta" / "info.json"
        if info_path.is_file():
            self._info = json.loads(info_path.read_text(encoding="utf-8"))
        ep_path = self.root / "meta" / "episodes.jsonl"
        rows: list[dict[str, Any]] = []
        if ep_path.is_file():
            for line in ep_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for name in [row.get("data_file"), *row.get("video_files", {}).values(), row.get("annotations_file")]:
                    if name is not None and (Path(name).is_absolute() or ".." in Path(name).parts):
                        raise ValueError(f"Invalid dataset path: {name}")
                if "episode_id" not in row and row.get("schema_version", self.info.get("schema_version")) == 2:
                    # Conservative identity for older manifests without stable IDs.
                    key = [self._info.get("env_id"), row.get("seed"), row["episode_idx"],
                           row.get("data_file"), row.get("length"), row.get("total_return")]
                    row["episode_id"] = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                if self.split is None or row.get("split") == self.split:
                    rows.append(row)
        self._episodes = rows
        stats_path = self.root / "meta" / "stats.npz"
        if stats_path.is_file():
            with np.load(stats_path, allow_pickle=False) as arc:
                self._stats = {k: arc[k] for k in arc.files}
        else:
            self._stats = None

    @property
    def info(self) -> dict[str, Any]:
        return self._info

    @property
    def episodes(self) -> list[dict[str, Any]]:
        return self._episodes

    @property
    def stats(self) -> dict[str, np.ndarray]:
        if self._stats is None:
            raise ValueError("Missing training stats; finalize the unfiltered training dataset first")
        return self._stats

    def validate(self, *, video=True):
        from .snapshot import validate

        return validate(self, video=video)

    @classmethod
    def merge(cls, datasets, out, *, reviews=()):
        """Publish a new v2 snapshot without modifying its sources."""
        from .snapshot import merge

        return merge(datasets, Path(out), reviews=reviews)

    def select(self, episode_ids, *, out, reviews=()):
        """Materialize stored integer episode IDs, not positions in a filtered reader."""
        from .snapshot import merge

        return merge([self], Path(out), reviews=reviews, selection=set(episode_ids))

    def descriptors(self, index):
        name = self.episodes[index].get("annotations_file")
        if not name:
            return []
        rows = [json.loads(line) for line in (self.root / name).read_text().splitlines()]
        if [r["t"] for r in rows] != list(range(self.episodes[index]["length"])):
            raise ValueError("Misaligned transition annotations")
        return [r["values"] for r in rows]

    def __len__(self) -> int:
        return len(self._episodes)

    def episode_index_by_id(self, episode_idx: int) -> int:
        """Resolve stored `episode_idx` (not list position) into an index into `self._episodes`."""
        for pos, meta in enumerate(self._episodes):
            if int(meta["episode_idx"]) == int(episode_idx):
                return pos
        raise KeyError(f"Episode id {episode_idx} not found in dataset {self.root}")

    def read_episode(
        self,
        index: int,
        *,
        load_video: bool = False,
        target_hw: tuple[int, int] | None = None,
    ) -> EpisodeData:
        meta = self._episodes[index]
        if meta.get("schema_version") == 3 or self.info.get("schema_version") == 3:
            raise ValueError("Use JointWindows for v3 data")
        arrays = _read_step_table(self.root / meta["data_file"])
        schema_ver = int(meta.get("schema_version") or (int(arrays["schema_version"]) if "schema_version" in arrays else 1))
        n_obs = int(arrays["state"].shape[0])
        n_trans = int(meta.get("length") or arrays["disc_action"].shape[0])
        # For Parquet v2 tables where transition columns are padded to n_obs, trim to n_trans
        if schema_ver >= 2 and arrays["disc_action"].shape[0] > n_trans:
            for k in ("disc_action", "cont_action", "reward", "terminated", "truncated", "done", "valid"):
                if k in arrays:
                    arrays[k] = arrays[k][:n_trans]

        pixels: np.ndarray | None = None
        if load_video and meta.get("video_files"):
            aids = meta["agent_ids"]
            per_agent = [
                decode_mp4_frames(self.root / meta["video_files"][aid], target_hw=target_hw)
                for aid in aids
            ]
            t_vid = min(n_obs, *(p.shape[0] for p in per_agent))
            pixels = np.stack([p[:t_vid] for p in per_agent], axis=1)  # (T_obs, V, H, W, 3)
            if t_vid < n_obs:
                for k in ("state", "privileged", "t_s", "wall_t_s", "tick"):
                    if k in arrays:
                        arrays[k] = arrays[k][:t_vid]
                n_obs = t_vid
                if "valid" in arrays:
                    valid_arr = arrays["valid"].copy()
                    valid_arr[max(n_obs - 1, 0) :] = False
                    arrays["valid"] = valid_arr

        state_arr = arrays["state"]
        priv_arr = arrays["privileged"]
        has_state = bool(meta.get("has_state")) if "has_state" in meta else bool(
            (state_arr.shape[-1] > 0 and not (state_arr.shape[-1] == 1 and np.allclose(state_arr, 0.0)))
            or priv_arr.shape[-1] > 0
        )
        has_reward = bool(meta.get("has_reward", True))
        return EpisodeData(
            episode_idx=int(meta["episode_idx"]),
            seed=meta.get("seed"),
            policy_tag=str(meta.get("policy_tag", "unknown")),
            split=str(meta.get("split", "train")),
            agent_ids=list(meta["agent_ids"]),
            state=state_arr,
            privileged=priv_arr,
            disc_action=arrays["disc_action"],
            cont_action=arrays["cont_action"],
            reward=arrays["reward"],
            done=arrays["done"],
            pixels=pixels,
            terminated=arrays.get("terminated"),
            truncated=arrays.get("truncated"),
            valid=arrays.get("valid"),
            t_s=arrays.get("t_s"),
            wall_t_s=arrays.get("wall_t_s"),
            tick=arrays.get("tick"),
            schema_version=schema_ver,
            has_state=has_state,
            has_reward=has_reward,
        )

    def iter_episodes(
        self,
        *,
        load_video: bool = False,
        target_hw: tuple[int, int] | None = None,
    ) -> Iterator[EpisodeData]:
        for idx in range(len(self)):
            yield self.read_episode(idx, load_video=load_video, target_hw=target_hw)

    def finalize(self, *, extra_info: dict[str, Any] | None = None) -> dict[str, Any]:
        """Compute running mean/std stats across train episodes and write `meta/stats.npz` + `meta/info.json`."""
        self.reload()
        if self.split is not None or self._readonly or (self.root / "meta/checksums.json").exists():
            raise ValueError("Cannot finalize a filtered or read-only dataset")
        if self.info.get("schema_version") == 3:
            raise ValueError("Do not finalize joint v3 data with a v2 writer")
        states, priv, deltas, rewards = (_Moments() for _ in range(4))
        priv_dims = set()
        agent_ids: list[str] | None = None
        has_state = False
        has_reward = False
        priv_dim = 0
        state_dim = 0
        measured_fps_vals: list[float] = []
        frame_hw: list[int] | None = None

        has_train = any(m.get("split", "train") == "train" for m in self._episodes)
        for idx, meta in enumerate(self._episodes):
            if agent_ids is None and meta.get("agent_ids"):
                agent_ids = list(meta["agent_ids"])
            elif agent_ids is not None and meta.get("agent_ids") and list(meta["agent_ids"]) != agent_ids:
                raise ValueError(
                    f"Inconsistent agent_ids across episodes: expected {agent_ids}, "
                    f"got {meta['agent_ids']} in episode {meta.get('episode_idx')}"
                )
            if meta.get("measured_fps") is not None:
                measured_fps_vals.append(float(meta["measured_fps"]))
            if frame_hw is None and meta.get("frame_hw"):
                frame_hw = [int(meta["frame_hw"][0]), int(meta["frame_hw"][1])]

            ep = self.read_episode(idx, load_video=False)
            has_state = has_state or ep.has_state
            has_reward = has_reward or ep.has_reward
            priv_dim = max(priv_dim, int(ep.privileged.shape[-1]))

            state_dim = max(state_dim, int(np.prod(ep.state.shape[1:])) if ep.has_state else 0)
            if meta.get("split", "train") != "train":
                continue

            if ep.state.shape[-1] > 0 and ep.has_state:
                g_s = ep.state.reshape(ep.state.shape[0], -1).astype(np.float32)
                states.update(g_s)
                if g_s.shape[0] > 1:
                    deltas.update(g_s[1:] - g_s[:-1])
            if ep.privileged.shape[-1] > 0:
                priv_dims.add(ep.privileged.shape[-1])
                if len(priv_dims) == 1:
                    priv.update(ep.privileged[:, 0, :])
            if ep.has_reward and ep.reward.size > 0:
                rewards.update(ep.reward.reshape(-1, 1))

        if len(priv_dims) > 1:
            # Variable entity lists cannot be normalized as one fixed vector.
            priv_dim, priv = 0, _Moments()
        s_mean, s_std = states.stats()
        p_mean, p_std = priv.stats()
        d_mean, d_std = deltas.stats(len(s_mean))
        r_mean, r_std = rewards.stats(1)

        meta_dir = self.root / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        if has_train:
            np.savez(
                meta_dir / "stats.tmp.npz",
                state_mean=s_mean, state_std=s_std, privileged_mean=p_mean, privileged_std=p_std,
                delta_state_mean=d_mean, delta_state_std=d_std, reward_mean=r_mean, reward_std=r_std,
            )
            (meta_dir / "stats.tmp.npz").replace(meta_dir / "stats.npz")
        else:
            (meta_dir / "stats.npz").unlink(missing_ok=True)

        info = dict(self._info)
        if extra_info:
            info.update(extra_info)
        info["schema_version"] = 2
        info["episodes"] = len(self._episodes)
        info["total_steps"] = int(sum(int(m.get("length", 0)) for m in self._episodes))
        info["has_state"] = bool(has_state)
        info["has_reward"] = bool(has_reward)
        # Preserve legacy v2 metadata only. Never put privileged columns in state stats.
        info["state_dim"] = state_dim if "action_source" in info else (state_dim or priv_dim)
        info["privileged_dim"] = int(priv_dim)
        if agent_ids:
            info["agent_ids"] = agent_ids
            info.setdefault("view_ids", agent_ids)
        if frame_hw is not None and not info.get("frame_hw"):
            info["frame_hw"] = frame_hw
        if measured_fps_vals:
            info["measured_fps"] = round(float(np.median(measured_fps_vals)), 3)
        fps_val = float(info.get("fps") or info.get("video_fps") or 10.0)
        ar_val = max(int(info.get("action_repeat") or 1), 1)
        info.setdefault("video_fps", fps_val)
        info.setdefault("decision_hz", round(fps_val / ar_val, 4))
        info.setdefault("state_hz", fps_val)
        from .writer import atomic_json
        atomic_json(meta_dir / "info.json", info)
        self.reload()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        policy_counts: dict[str, int] = {}
        splits: dict[str, int] = {}
        returns: list[float] = []
        wins = 0
        steps = 0
        for m in self._episodes:
            tag = str(m.get("policy_tag", "unknown"))
            policy_counts[tag] = policy_counts.get(tag, 0) + 1
            sp = str(m.get("split", "train"))
            splits[sp] = splits.get(sp, 0) + 1
            returns.append(float(m.get("total_return", 0.0)))
            wins += int(bool(m.get("success", False)))
            steps += int(m.get("length", 0))
        return {
            "root": str(self.root),
            "env_id": self._info.get("env_id"),
            "episodes": len(self._episodes),
            "total_steps": steps,
            "splits": splits,
            "policies": policy_counts,
            "mean_return": round(float(np.mean(returns)), 4) if returns else 0.0,
            "win_rate": round(wins / max(len(self._episodes), 1), 4),
            "state_dim": self._info.get("state_dim"),
            "disc_heads": self._info.get("disc_heads"),
            "cont_dim": self._info.get("cont_dim"),
        }

    def push_to_hub(self, repo_id: str, *, private: bool = True, token: str | None = None) -> str:
        """Upload a validated snapshot without privileged arrays or raw annotations."""
        from tempfile import TemporaryDirectory
        from huggingface_hub import HfApi
        from .snapshot import merge

        if self.split is not None:
            raise ValueError("Materialize a subset with select() before publishing")
        with TemporaryDirectory() as tmp:
            export = merge([self], Path(tmp) / "export", redact=True)
            (export.root / "README.md").write_text(
                f"# VidyaGym: {export.info['env_id']}\n\n"
                f"{len(export)} episodes. Splits: {export.summary()['splits']}. "
                f"Decision rate: {export.info.get('decision_hz')} Hz. "
                "See meta/info.json for action order and recording settings. "
                "Numeric observations, requested controls, outcomes and recorded views; "
                "privileged arrays and raw descriptors omitted. "
                "Expert labels require explicit reviews. No game or teacher code included.\n"
            )
            api = HfApi(token=token)
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
            current = api.dataset_info(repo_id)
            if current.private != private:
                raise ValueError("Requested visibility differs from the existing repository")
            receipt = api.upload_folder(folder_path=str(export.root), repo_id=repo_id,
                                        repo_type="dataset", parent_commit=current.sha)
        return f"https://huggingface.co/datasets/{repo_id}/tree/{receipt.oid}"

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        local_dir: str | os.PathLike[str] | None = None,
        split: str | None = None,
        token: str | None = None,
        revision: str | None = None,
    ) -> VidyaDataset:
        """Download a published VidyaDataset from HuggingFace Datasets Hub."""
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir) if local_dir is not None else None,
            revision=revision,
            token=token,
        )
        dataset = cls(path, split=split)
        dataset._readonly = True
        dataset.validate(video=False).raise_for_errors()
        return dataset
