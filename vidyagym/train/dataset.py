"""PyTorch Dataset over in-memory rollouts or saved VidyaGym `.json` + `.frames.npz` traces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vidyagym.gym.traces.format import frames_path
from vidyagym.gym.traces.io import read_trace
from vidyagym.train.policy import ActionCodec, extract_agent_obs


class PolicySamples:
    """Causal, pixel-only decision windows. Decode at most one episode at a time."""

    def __init__(self, dataset, *, split="train", agent="agent_0", history=1,
                 labels="expert", inputs=("pixels",)):
        from vidyagym.data.snapshot import reviewed_mask

        if history < 1 or labels not in {"expert", "recorded"} or inputs != ("pixels",):
            raise ValueError("Expected positive history, expert/recorded labels and pixel inputs")
        if dataset.info.get("action_repeat") != 1 or dataset.info.get("action_source", "requested") != "requested":
            raise ValueError("BC requires original per-decision requests (action_repeat=1)")
        if dataset.info["agent_ids"] != dataset.info.get("view_ids", dataset.info["agent_ids"]):
            raise ValueError("Expected a matching recorded view for each agent")
        self.dataset = dataset
        self.agent = dataset.info["agent_ids"].index(agent)
        self.history = history
        self.rows = []
        self.groups = []
        self._episode = self._index = None
        for i, row in enumerate(dataset.episodes):
            if row["split"] != split:
                continue
            ep = dataset.read_episode(i)
            if ep.schema_version != 2 or ep.n_obs != ep.n_transitions + 1:
                raise ValueError("Expected T+1 observations")
            eligible = reviewed_mask(row, ep) if labels == "expert" else ep.valid
            first = len(self.rows)
            start = 0
            for t, ok in enumerate(eligible & ep.valid):
                if ok:
                    self.rows.append((i, start, t))
                if not ok or ep.done[t]:
                    start = t + 1
            if first < len(self.rows):
                if not row.get("video_files", {}).get(agent):
                    raise ValueError(f"Missing RGB for {agent}")
                self.groups.append(range(first, len(self.rows)))
        if not self.rows:
            raise ValueError(f"No {labels} decisions in {split}; provide reviewed intervals or request recorded labels")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i, start, t = self.rows[index]
        if i != self._index:
            ep = self.dataset.read_episode(i, load_video=True)
            if ep.pixels is None or len(ep.pixels) != ep.n_transitions + 1:
                raise ValueError("Incomplete episode video")
            self._episode, self._index = ep, i
        ep = self._episode
        frames = np.maximum(start, np.arange(t + 1 - self.history, t + 1))
        return dict(pixels=ep.pixels[frames, self.agent],
                    disc_action=ep.disc_action[t, self.agent].copy(),
                    cont_action=ep.cont_action[t, self.agent].copy())

    def batches(self, rng, size, pixel_size):
        """Shuffle within shuffled episodes to avoid decoding an MP4 per random row."""
        for group in rng.permutation(len(self.groups)):
            order = rng.permutation(self.groups[group])
            for offset in range(0, len(order), size):
                batch = [self[j] for j in order[offset:offset + size]]
                px = [extract_agent_obs({"pixels": r["pixels"][-1]}, pixel_size=pixel_size)[0] for r in batch]
                yield (np.stack(px), np.zeros((len(batch), 1), np.float32),
                       np.stack([r["disc_action"] for r in batch]), np.stack([r["cont_action"] for r in batch]))


@dataclass
class Transition:
    pixels: np.ndarray | None  # float32 (3, H, W) in [0, 1]
    state: np.ndarray  # float32 (D,)
    disc_action: np.ndarray  # int64 (K,)
    cont_action: np.ndarray  # float32 (C,)
    reward: float = 0.0
    done: bool = False


class TraceDataset:
    """Indexable PyTorch-compatible Dataset of `(pixels, state, disc_action, cont_action, reward, done)`."""

    def __init__(self, samples: list[Transition]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        item: dict[str, Any] = {
            "state": s.state,
            "disc_action": s.disc_action,
            "cont_action": s.cont_action,
            "reward": np.float32(s.reward),
            "done": np.bool_(s.done),
        }
        if s.pixels is not None:
            item["pixels"] = s.pixels
        return item

    @classmethod
    def from_traces(
        cls,
        paths: list[str | Path],
        codec: ActionCodec,
        *,
        pixel_size: int = 64,
    ) -> TraceDataset:
        """Load one or more recorded VidyaGym trace files (1-agent or N-agent) into transitions."""
        samples: list[Transition] = []
        for raw_path in paths:
            p = Path(raw_path)
            lines = read_trace(p)
            npz_file = frames_path(p)
            archive = np.load(npz_file, allow_pickle=False) if npz_file.is_file() else None
            try:
                prev_obs: Any = None
                prev_frames: dict[str, str] | None = None
                prev_frame: str | None = None
                for line in lines:
                    ltype = line.get("type")
                    if ltype == "reset":
                        prev_obs = line.get("observation")
                        prev_frames = line.get("frames") if isinstance(line.get("frames"), dict) else None
                        prev_frame = line.get("frame") if isinstance(line.get("frame"), str) else None
                    elif ltype == "step" and prev_obs is not None:
                        act = line.get("action")
                        rew = line.get("reward", 0.0)
                        done = bool(line.get("terminated") or line.get("truncated"))
                        if isinstance(prev_obs, dict) and "state" not in prev_obs and isinstance(act, dict):
                            for aid, a_obs in prev_obs.items():
                                if aid not in act:
                                    continue
                                obs_in = dict(a_obs) if isinstance(a_obs, dict) else {"state": a_obs}
                                h = prev_frames.get(aid) if prev_frames else prev_frame
                                if archive is not None and h and h in archive:
                                    obs_in["pixels"] = archive[h]
                                px, st = extract_agent_obs(obs_in, pixel_size=pixel_size)
                                d_act, c_act = codec.encode(act[aid])
                                r = float(rew.get(aid, 0.0)) if isinstance(rew, dict) else float(rew)
                                samples.append(Transition(px, st, d_act, c_act, r, done))
                        else:
                            obs_in = dict(prev_obs) if isinstance(prev_obs, dict) else {"state": prev_obs}
                            if archive is not None and prev_frame and prev_frame in archive:
                                obs_in["pixels"] = archive[prev_frame]
                            px, st = extract_agent_obs(obs_in, pixel_size=pixel_size)
                            d_act, c_act = codec.encode(act)
                            samples.append(Transition(px, st, d_act, c_act, float(rew), done))
                        prev_obs = line.get("observation")
                        prev_frames = line.get("frames") if isinstance(line.get("frames"), dict) else None
                        prev_frame = line.get("frame") if isinstance(line.get("frame"), str) else None
            finally:
                if archive is not None:
                    archive.close()
        return cls(samples)
