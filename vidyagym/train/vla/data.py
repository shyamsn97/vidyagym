"""Read complete v2 decision pairs without passing game state to a policy."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from vidyagym.data import VidyaDataset


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(f"{a.shape}:{a.dtype}".encode())
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


@dataclass
class Clip:
    rgb: np.ndarray
    held: np.ndarray
    degrees: np.ndarray
    source: dict

    def identity(self):
        return {
            **self.source,
            "frames": len(self.rgb),
            "rgb_sha256": digest(self.rgb),
            "target_sha256": digest(self.held, self.degrees),
        }


def project(ep, info, spec):
    n = ep.n_transitions
    if (
        not n
        or ep.schema_version != 2
        or ep.split != "train"
        or ep.agent_ids != ["agent_0"]
        or info["view_ids"] != ep.agent_ids
        or ep.n_obs != n + 1
        or ep.pixels is None
        or ep.pixels.dtype != np.uint8
        or ep.pixels.shape != (n + 1, 1, *info["frame_hw"], 3)
        or ep.disc_action.shape[:2] != (n, 1)
        or ep.cont_action.shape[:2] != (n, 1)
        or ep.valid.shape != (n,)
        or not ep.valid.all()
        or ep.done[:-1].any()
    ):
        raise ValueError("Expected a contiguous single-player v2 train clip with T+1 RGB frames")
    if (
        ep.t_s is None
        or ep.t_s.shape != (n + 1,)
        or not np.isfinite(ep.t_s).all()
        or not (np.diff(ep.t_s) > 0).all()
    ):
        raise ValueError("Expected increasing observation timestamps")
    held, degrees = spec.targets(info, ep.disc_action[:, 0], ep.cont_action[:, 0])
    source = dict(
        env=info["env_id"],
        episode=ep.episode_idx,
        seed=ep.seed,
        split=ep.split,
        policy=ep.policy_tag,
        view=ep.agent_ids[0],
        hz=info["decision_hz"],
        interval_ms=np.percentile(np.diff(ep.t_s) * 1000, [0, 50, 95, 100]).tolist(),
    )
    # The final post-step observation has no teacher request.
    return Clip(ep.pixels[:-1, 0], held, degrees, source)


def read_clip(path, episode, spec, *, env_id, hz, labels=None):
    """Read one contiguous clip. Dataset inputs default to reviewed expert actions.

    The historical path-based pilot retains its explicit teacher-tag audit.
    Use labels="recorded" only for diagnostic fits on unreviewed requests.
    """
    from vidyagym.data.snapshot import reviewed_mask

    is_dataset = isinstance(path, VidyaDataset)
    ds = path if is_dataset else VidyaDataset(path, split="train")
    if not ds.episodes:
        raise ValueError(f"No training episodes at {path}")
    if ds.info["env_id"] != env_id or ds.info["decision_hz"] != hz or ds.info["action_repeat"] != 1:
        raise ValueError(f"Expected {env_id} at {hz} Hz with repeat=1")
    index = ds.episode_index_by_id(episode)
    ep = ds.read_episode(index, load_video=True)
    row = ds.episodes[index]
    if labels is None and not is_dataset:
        if ep.policy_tag != "teacher":
            raise ValueError(f"Episode {episode} not marked teacher")
        return project(ep, ds.info, spec)
    labels = "expert" if labels is None else labels
    if labels not in ("expert", "recorded") or ds.info.get("action_source", "requested") != "requested":
        raise ValueError("Expected expert or recorded per-decision requests")
    if labels == "expert" and not reviewed_mask(row, ep).all():
        raise ValueError("This contiguous clip needs expert reviews for every decision")
    clip = project(ep, ds.info, spec)
    clip.source.update(episode_id=row["episode_id"], labels=labels)
    return clip
