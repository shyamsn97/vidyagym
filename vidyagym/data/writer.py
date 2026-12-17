"""Single-writer episode commits. The manifest is the visibility boundary."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .dataset import VidyaDataset
from .recorder import RecordVideo
from .world_schema import validate_splits


def source_hash(obj):
    if obj is None:
        return None
    try:
        path = inspect.getsourcefile(obj if inspect.isroutine(obj) else type(obj))
        if path and Path(path).is_file():
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (TypeError, OSError):
        pass
    return None


def environment_id(env):
    config = getattr(env.unwrapped, "config", None)
    if getattr(config, "game", None) and getattr(config, "task", None):
        return f"{config.game}/{config.task}"
    return getattr(env.unwrapped, "id", None) or getattr(env.spec, "id", "custom_env")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def payloads(row):
    yield row["data_file"]
    yield from row.get("video_files", {}).values()
    if row.get("annotations_file"):
        yield row["annotations_file"]


class DatasetWriter:
    def __init__(self, root, info, *, staged=False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset = VidyaDataset(root)
        if (self.root / "meta/checksums.json").exists():
            raise ValueError("Cannot append to an immutable snapshot; collect to a new root")
        self.info = json.loads(json.dumps(info))
        for key, value in self.info.items():
            if key in self.dataset.info and value != self.dataset.info[key]:
                raise ValueError(f"Incompatible dataset field: {key}")
        self.rows = list(self.dataset.episodes)
        self.staged = staged
        self.ids = {row["episode_id"] for row in self.rows}
        self.next_index = max((r["episode_idx"] for r in self.rows), default=-1) + 1

    def _publish_manifest(self, rows):
        validate_splits(rows)
        manifest = self.root / "meta/episodes.jsonl"
        tmp = manifest.with_suffix(".tmp")
        with tmp.open("w") as stream:
            for item in rows:
                stream.write(json.dumps(item, allow_nan=False) + "\n")
        tmp.replace(manifest)

    def commit(self, stage, row):
        if row["episode_idx"] < self.next_index:
            raise ValueError("Episode index already committed")
        if self.rows and row["agent_ids"] != self.rows[0]["agent_ids"]:
            raise ValueError("Agent layout changed")
        if row["episode_id"] in self.ids:
            raise ValueError("Duplicate episode identity")
        if not self.rows:
            self.info.setdefault("agent_ids", row["agent_ids"])
            self.info.setdefault("view_ids", row["agent_ids"])
            if row.get("frame_hw"):
                self.info.setdefault("frame_hw", row["frame_hw"])
            atomic_json(self.root / "meta/info.json", self.info)
        for rel in payloads(row):
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / rel, dest)
        if not self.staged:
            self._publish_manifest([*self.rows, row])
        self.ids.add(row["episode_id"])
        self.rows.append(row)
        self.next_index = row["episode_idx"] + 1

    def finalize(self):
        if self.staged and self.rows:
            self._publish_manifest(self.rows)
        self.dataset.finalize(extra_info=self.info)
        return self.dataset


class Recording(RecordVideo):
    """Dataset recording session. Never closes the caller's environment."""

    def __init__(
        self,
        env,
        out,
        *,
        env_id=None,
        fps=10,
        frame="640x360",
        action_repeat=1,
        start_episode_idx=None,
        **kwargs,
    ):
        if fps <= 0 or action_repeat < 1:
            raise ValueError("Expected positive fps and action_repeat")
        super().__init__(env, out, fps=fps, frame_hw=frame, **kwargs)
        codec = self.codec
        info = dict(
            env_id=env_id or environment_id(env),
            schema_version=2,
            fps=fps,
            video_fps=float(fps),
            decision_hz=fps / action_repeat,
            action_repeat=action_repeat,
            state_hz=float(fps),
            clock="sim",
            action_source="requested",
            disc_heads=list(codec.disc_heads),
            disc_names=list(codec.disc_names),
            cont_dim=codec.cont_dim,
            cont_names=list(codec.cont_names),
            action_codec=codec.to_dict(),
        )
        if self.frame_hw:
            info["frame_hw"] = list(self.frame_hw)
        self.writer = DatasetWriter(out, info)
        self.dataset = self.writer.dataset
        self._next_ep_idx = self.writer.next_index if start_episode_idx is None else start_episode_idx
        if self._next_ep_idx < self.writer.next_index:
            raise ValueError("Cannot overwrite a committed episode")
        self._pending = {}
        self._stage = TemporaryDirectory(dir=self.directory)
        self._episode_dir = Path(self._stage.name)
        self._commit = self._publish
        self._closed = False
        self._descriptor_hash = source_hash(self.describe)

    def begin_episode(
        self,
        *,
        policy,
        split="train",
        start_family=None,
        policy_revision=None,
        branch_family=None,
        episode_id=None,
    ):
        if not policy or split not in {"train", "val", "test"}:
            raise ValueError("Provide a policy name and train/val/test split")
        self.policy_tag, self.split = policy, split
        self._pending = dict(
            start_family=start_family,
            branch_family=branch_family,
            policy_revision=policy_revision,
            episode_id=episode_id,
        )

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Recording is closed")
        obs, info = super().reset(seed=seed, options=options)
        self._context, self._pending = self._pending, {}
        self._context.update(
            episode_id=self._context.get("episode_id") or uuid4().hex,
            start_family=self._context.get("start_family") or (f"seed:{seed}" if seed is not None else None),
            reset_options=json.loads(json.dumps(options or {})),
            fingerprint=info.get("fingerprint"),
            reset_skip_frames=self.reset_skip_frames,
        )
        return obs, info

    def _publish(self, meta):
        row = {**meta.to_dict(), **self._context}
        row["end_reason"] = self._ending
        if self.describe is not None:
            if len(self.descriptors) != meta.length:
                raise ValueError("Misaligned descriptors")
            row["annotations_file"] = f"annotations/ep_{meta.episode_idx:06d}.jsonl"
            row["descriptor_revision"] = self._descriptor_hash
            path = self._episode_dir / row["annotations_file"]
            path.parent.mkdir(exist_ok=True)
            with path.open("w") as f:
                for t, values in enumerate(self.descriptors):
                    f.write(json.dumps({"t": t, "values": values}, allow_nan=False) + "\n")
        self.writer.commit(self._episode_dir, row)

    def step(self, action):
        if self._recorder is None:
            raise RuntimeError("Reset before stepping")
        self._ending = "environment"
        result = super().step(action)
        self._ending = "cap"
        return result

    def finish_episode(self):
        self._ending = "cap"
        self._finish_episode(success=False)

    @property
    def elapsed_seconds(self):
        return self._prev_t_s

    def close(self, *, abort=False):
        if self._closed:
            return
        self._closed = True
        try:
            if abort and self._recorder is not None:
                self._recorder.abort()
            else:
                self.finish_episode()
            self.writer.finalize()
        finally:
            self._stage.cleanup()

    def __exit__(self, exc_type, exc, traceback):
        self.close(abort=exc_type is not None)


def record(env, out, **kwargs):
    """Record Gym reset/step calls into a dataset, leaving the game open."""
    return Recording(env, out, **kwargs)
