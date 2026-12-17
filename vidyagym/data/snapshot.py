"""Immutable v2 snapshots; no training, Hub or game imports."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .codec import ActionCodec
from .dataset import VidyaDataset
from .world_schema import validate_splits
from .writer import DatasetWriter, atomic_json, payloads

CONTRACT = (
    "schema_version",
    "env_id",
    "agent_ids",
    "view_ids",
    "action_codec",
    "disc_names",
    "disc_heads",
    "cont_names",
    "cont_dim",
    "frame_hw",
    "action_repeat",
    "decision_hz",
    "fps",
    "video_fps",
    "state_hz",
    "clock",
    "action_source",
    "schema_digest",
    "build_id",
    "bridge_revision",
    "state_dim",
)


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)

    def raise_for_errors(self):
        if self.errors:
            raise ValueError("; ".join(self.errors))


def checked_file(root, name):
    path = root / name
    # Hub cache snapshots link to sibling, content-addressed blobs.
    target = path.resolve()
    cached = (
        root.parent.name == "snapshots"
        and root.parent.parent.name.startswith("datasets--")
        and target.parent == (root.parent.parent / "blobs").resolve()
    )
    if not (target.is_relative_to(root.resolve()) or cached) or not path.is_file():
        raise ValueError(f"Missing or external payload: {name}")
    return path


def checksums(ds):
    names = ["meta/info.json", "meta/episodes.jsonl"]
    if (ds.root / "meta/stats.npz").is_file():
        names.append("meta/stats.npz")
    for row in ds.episodes:
        names.extend(payloads(row))
    result = {}
    for name in names:
        with checked_file(ds.root, name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def reviewed_mask(row, ep):
    approved = np.zeros(ep.n_transitions, dtype=bool)
    occupied = np.zeros_like(approved)
    for review in row.get("reviews", []):
        start, stop = review["start"], review["stop"]
        if (
            not 0 <= start < stop <= ep.n_transitions
            or occupied[start:stop].any()
            or not review.get("source")
            or not review.get("review_revision")
            or review.get("label") not in {"expert", "exclude"}
        ):
            raise ValueError("Invalid, overlapping or unattributed review")
        occupied[start:stop] = True
        if review["label"] == "expert":
            if not ep.valid[start:stop].all():
                raise ValueError("Cannot approve invalid transitions")
            approved[start:stop] = True
    return approved


def _check_episode(ds, index, video):
    row = ds.episodes[index]
    if row.get("schema_version") != 2 or row.get("split") not in {"train", "val", "test"}:
        raise ValueError("Expected a v2 episode with an explicit split")
    for name in payloads(row):
        checked_file(ds.root, name)
    ep = ds.read_episode(index)
    n, agents = ep.n_transitions, len(ep.agent_ids)
    if not n or n != row["length"] or ep.n_obs != n + 1 or row.get("n_obs", n + 1) != n + 1:
        raise ValueError("Expected T+1 observations and T transitions")
    if (
        ep.agent_ids != ds.info["agent_ids"]
        or ep.state.shape[:2] != (n + 1, agents)
        or ep.privileged.shape[:2] != (n + 1, agents)
        or ep.reward.shape != (n, agents)
        or ep.cont_action.shape != (n, agents, ds.info["cont_dim"])
        or ep.disc_action.shape != (n, agents, len(ds.info["disc_heads"]))
    ):
        raise ValueError("Incompatible agent or action layout")
    if any(x.shape != (n,) for x in (ep.valid, ep.done, ep.terminated, ep.truncated)):
        raise ValueError("Incompatible transition masks")
    if ep.done[:-1].any() or not np.array_equal(ep.done, ep.terminated | ep.truncated):
        raise ValueError("Inconsistent endings")
    if (
        ep.t_s is None
        or ep.t_s.shape != (n + 1,)
        or not np.isfinite(ep.t_s).all()
        or (np.diff(ep.t_s)[ep.valid] <= 0).any()
    ):
        raise ValueError("Invalid transition clock")
    if (
        not np.isfinite(ep.cont_action).all()
        or not np.isfinite(ep.reward).all()
        or (ep.disc_action < 0).any()
        or (ep.disc_action >= np.asarray(ds.info["disc_heads"])).any()
    ):
        raise ValueError("Invalid controls or rewards")
    reviewed_mask(row, ep)
    ds.descriptors(index)
    files = row.get("video_files", {})
    if bool(files) != row["has_video"] or (files and set(files) != set(ep.agent_ids)):
        raise ValueError("Missing or unexpected views")
    if video:
        for name in files.values():
            # Count decoded frames without buffering an entire RGB episode.
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=height,width,nb_read_frames",
                    "-of",
                    "json",
                    str(ds.root / name),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            stream = json.loads(probe.stdout)["streams"][0]
            if (
                probe.stderr
                or int(stream["nb_read_frames"]) != n + 1
                or [stream["height"], stream["width"]] != ds.info["frame_hw"]
            ):
                raise ValueError("Wrong video frame count or dimensions")


def validate(ds, *, video=True):
    report = Validation()
    try:
        if not len(ds) or ds.info.get("schema_version") != 2:
            raise ValueError("Expected a nonempty v2 dataset")
        full = ds if ds.split is None else VidyaDataset(ds.root)
        validate_splits(full.episodes)
        if len({r["episode_id"] for r in full.episodes}) != len(full):
            raise ValueError("Duplicate episode identity")
        for names, count in (("disc_names", len(ds.info["disc_heads"])), ("cont_names", ds.info["cont_dim"])):
            if len(ds.info[names]) != count or len(set(ds.info[names])) != count:
                raise ValueError(f"Inconsistent {names}")
        if ds.info.get("action_codec") is not None:
            codec = ActionCodec.from_dict(ds.info["action_codec"])
            if (
                list(codec.disc_names) != ds.info["disc_names"]
                or list(codec.cont_names) != ds.info["cont_names"]
                or list(codec.disc_heads) != ds.info["disc_heads"]
            ):
                raise ValueError("Action names or sizes differ from the codec")
        file = ds.root / "meta/checksums.json"
        if file.exists() and json.loads(file.read_text()) != checksums(full):
            raise ValueError("Snapshot checksum mismatch")
        for i in range(len(ds)):
            _check_episode(ds, i, video)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        IndexError,
        subprocess.CalledProcessError,
    ) as exc:
        report.errors.append(f"{ds.root}: {exc}")
    return report


def _copy_episode(ds, row, stage, index, redact):
    stem = f"ep_{index:06d}"
    result = dict(row, episode_idx=index)
    data = checked_file(ds.root, row["data_file"])
    if redact:
        # Rebuild the numeric table from known columns, never forward arbitrary archive members.
        ep = ds.read_episode(ds.episode_index_by_id(row["episode_idx"]))
        result["data_file"] = f"data/{stem}.npz"
        columns = {
            k: getattr(ep, k)
            for k in (
                "state",
                "disc_action",
                "cont_action",
                "reward",
                "valid",
                "terminated",
                "truncated",
                "done",
                "t_s",
                "wall_t_s",
                "tick",
            )
            if getattr(ep, k) is not None
        }
        np.savez_compressed(
            stage / result["data_file"], schema_version=2, privileged=ep.privileged[..., :0], **columns
        )
        public_fields = {
            "episode_idx",
            "episode_id",
            "schema_version",
            "seed",
            "split",
            "policy_tag",
            "policy_revision",
            "start_family",
            "branch_family",
            "match_id",
            "length",
            "n_obs",
            "total_return",
            "success",
            "agent_ids",
            "has_video",
            "has_state",
            "has_reward",
            "measured_fps",
            "frame_hw",
            "speed",
            "wall_duration_s",
            "achieved_speed",
            "data_file",
            "reset_skip_frames",
            "end_reason",
        }
        result = {k: v for k, v in result.items() if k in public_fields}
        if row.get("reviews"):
            result["reviews"] = [
                {k: r[k] for k in ("start", "stop", "label", "source", "review_revision")}
                for r in row["reviews"]
            ]
    else:
        result["data_file"] = f"data/{stem}{data.suffix}"
        shutil.copyfile(data, stage / result["data_file"])
        if row.get("annotations_file"):
            result["annotations_file"] = f"annotations/{stem}.jsonl"
            shutil.copyfile(
                checked_file(ds.root, row["annotations_file"]), stage / result["annotations_file"]
            )
    result["video_files"] = {}
    for view, name in row.get("video_files", {}).items():
        if "/" in view or "\\" in view:
            raise ValueError("Invalid view name")
        target = f"videos/{stem}_{view}.mp4"
        shutil.copyfile(checked_file(ds.root, name), stage / target)
        result["video_files"][view] = target
    return result


def merge(datasets, out, *, reviews=(), selection=None, redact=False):
    sources = list(datasets)
    if not sources or out.exists():
        raise ValueError("Provide source datasets and a new output directory")
    contract = {k: sources[0].info[k] for k in CONTRACT if k in sources[0].info}
    pending = {}
    for review in reviews:
        entry = dict(review)
        pending.setdefault(entry.pop("episode_id"), []).append(entry)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "snapshot"
        # The whole root is invisible until rename, so publish one manifest per merge.
        writer = DatasetWriter(root, contract, staged=True)
        stage = Path(tmp) / "stage"
        for folder in ("data", "videos", "annotations"):
            (stage / folder).mkdir(parents=True)
        seen = set()
        for ds in sources:
            if {k: ds.info[k] for k in CONTRACT if k in ds.info} != contract:
                raise ValueError("Incompatible dataset contracts")
            ds.validate(video=False).raise_for_errors()
            for row in ds.episodes:
                if selection is not None and row["episode_idx"] not in selection:
                    continue
                if row["episode_id"] in seen:
                    raise ValueError("Duplicate episode identity")
                seen.add(row["episode_id"])
                new = _copy_episode(ds, row, stage, len(seen) - 1, redact)
                if row["episode_id"] in pending:
                    new["reviews"] = [*row.get("reviews", []), *pending.pop(row["episode_id"])]
                if new.get("start_family") is None and new.get("seed") is not None:
                    new["start_family"] = f"seed:{new['seed']}"
                writer.commit(stage, new)
        if pending or (selection is not None and len(seen) != len(selection)):
            raise ValueError("Unknown episode selection or review")
        ds = writer.finalize()
        ds.validate().raise_for_errors()
        atomic_json(root / "meta/checksums.json", checksums(ds))
        root.rename(out)
    return VidyaDataset(out)
