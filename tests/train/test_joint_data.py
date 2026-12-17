"""Offline contract tests. No model, decoder, live game or downloaded weights."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from vidyagym.data import VidyaDataset, VideoEpisodeRecorder
from vidyagym.data.joint import JointWindows, write_joint_episode
from vidyagym.data.world_schema import ClockSpec, WorldSchema, validate_splits


def test_historical_g2_when_available(tmp_path):
    """Optional local regression: the original 16 recordings, no decoding or model."""
    root = Path(__file__).resolve().parents[2] / "examples/ror2"
    recording = root / "train_drift_1212/dataset_g2/dataset_g2"
    if not (recording / "meta/episodes.jsonl").is_file():
        pytest.skip("Optional historical G2 recording not installed")
    ds = VidyaDataset(recording)
    cfg = SimpleNamespace(
        **dict(
            ds.info,
            state_dim=0,
            entity_dim=0,
            view_owners=[0],
            frame_hw=[64, 128],
            predict_outcomes=True,
        )
    )
    cache_dir = root / "train_wddq_smoke/cache/with_reset"
    if not all((cache_dir / f"ep_{m['episode_idx']:06d}.npy").is_file() for m in ds.episodes):
        # Stand in only for visual grids, never for timestamps, actions or labels.
        cache_dir = tmp_path
        for m in ds.episodes:
            np.save(
                cache_dir / f"ep_{m['episode_idx']:06d}.npy",
                np.zeros((m["n_obs"], 1, 8, 64), np.float16),
            )
    for split, count in (("train", 2028), ("val", 676)):
        windows = JointWindows(ds, cache_dir, cfg, split=split, length=16)
        assert len(windows) == count and windows.terminals == 0
        expected = [
            (m["episode_idx"], start)
            for m in ds.episodes
            if m["split"] == split
            for start in range(m["length"] - 15)
        ]
        assert windows.rows == expected
        for i, (ep_id, start) in enumerate(expected):
            if start == 0:
                ep = ds.read_episode(ds.episode_index_by_id(ep_id))
            row = windows[i]
            assert "state" not in row and "entities" not in row and row["valid"].all()
            assert row["z"].shape == (17, 1, 8, 64)
            np.testing.assert_array_equal(
                row["dt"], np.diff(ep.t_s[start : start + 17]).astype(np.float32)
            )
            np.testing.assert_array_equal(row["disc"], ep.disc_action[start : start + 16])
            np.testing.assert_array_equal(row["cont"], ep.cont_action[start : start + 16])
            np.testing.assert_array_equal(row["reward"], ep.reward[start : start + 16])


def config(**kwargs):
    return SimpleNamespace(
        **{
            "agent_ids": ["b", "a"],
            "disc_heads": [3],
            "disc_names": ["move"],
            "cont_names": ["yaw"],
            "cont_dim": 1,
            "frame_hw": [32, 64],
            "video_fps": 60,
            "state_dim": 2,
            "entity_dim": 0,
            "view_owners": [],
            "predict_outcomes": True,
            **kwargs,
        }
    )


def v2(root, *, ids=("b", "a"), flags="...T", state=True):
    rec = VideoEpisodeRecorder(root, 9, record_video=False)
    obs = {}
    for i in range(len(flags) + 1):
        obs = dict(
            agent_ids=list(ids),
            pixels={},
            state={x: np.array([i, j] if state else []) for j, x in enumerate(ids)},
            privileged={x: np.array([100 + i, 200]) for x in ids},
            t_s=i * (i + 1) / 32,
            tick=4 * i,
        )
        if i == len(flags):
            rec.append_final_observation(**obs)
            break
        rec.append(
            **obs,
            disc_action={x: np.array([(i + j) % 3]) for j, x in enumerate(ids)},
            cont_action={x: np.array([10 * j + i]) for j, x in enumerate(ids)},
            reward={x: 100 * j + i for j, x in enumerate(ids)},
            terminated=flags[i] == "T",
            truncated=flags[i] == "X",
            valid=flags[i] != "-",
        )
    rec.close()
    ds = VidyaDataset(root)
    ds.finalize(extra_info=dict(disc_heads=[3], disc_names=["move"], cont_dim=1, cont_names=["yaw"]))
    return ds


def cache(root, frames, views, missing=None):
    z = np.zeros((frames, views, 2, 64), np.float16)
    z += (np.arange(frames)[:, None] * 10 + np.arange(views))[..., None, None]
    if missing is not None:
        z[missing] = np.nan
    np.save(root / "ep_000009.npy", z)
    return root


def test_v2_g2_rgb_only_outgoing_alignment_and_wall_time(tmp_path):
    ds = v2(tmp_path, ids=("agent_0",), flags=".....")
    shard = tmp_path / ds.episodes[0]["data_file"]
    before = shard.read_bytes()
    cfg = config(agent_ids=["agent_0"], state_dim=0, view_owners=[0], predict_outcomes=False)
    windows = JointWindows(ds, cache(tmp_path, 6, 1), cfg, split="train", length=3)
    assert windows.clock_source == "wall" and windows.terminals == 0
    assert windows.rows == [(9, 0), (9, 1), (9, 2)]
    assert "state" not in windows[0] and "reward" not in windows[0]
    assert "privileged" not in windows[0] and "entities" not in windows[0]
    assert windows[0]["z"].shape == (4, 1, 2, 64)
    assert windows[0]["z"][:, 0, 0, 0].tolist() == [0, 10, 20, 30]
    last = windows[-1]
    assert last["z"][:, 0, 0, 0].tolist() == [20, 30, 40, 50]
    assert last["disc"][:, 0, 0].tolist() == [2, 0, 1]
    assert last["cont"][:, 0, 0].tolist() == [2, 3, 4]
    torch.testing.assert_close(last["dt"], torch.tensor([3, 4, 5]) / 16)
    assert last["end_known"].tolist() == [True, True, False]
    assert shard.read_bytes() == before
    # A new read must be independent of even nonfinite future structured fields.
    ep = ds.read_episode(0)
    ep.state[:] = np.nan
    ep.privileged[:] = np.nan
    ds.read_episode = lambda _: ep
    other = JointWindows(ds, tmp_path, cfg, split="train", length=3)
    torch.testing.assert_close(other[-1], last)


@pytest.mark.parametrize("flag", ["T", "X"])
def test_v2_fixed_roster_hybrid_final_label_and_view_order(tmp_path, flag):
    ds = v2(tmp_path, flags="..." + flag)
    cfg = config(view_owners=[0, 1])
    windows = JointWindows(ds, cache(tmp_path, 5, 2), cfg, split="train", length=3)
    assert windows.rows == [(9, 0), (9, 1)] and windows.terminals == int(flag == "T")
    row = windows[-1]
    assert row["z"][-1, :, 0, 0].tolist() == [40, 41]
    assert row["state"][-1].tolist() == [[4, 0], [4, 1]]
    assert row["disc"][-1, :, 0].tolist() == [0, 1]
    assert row["cont"][-1, :, 0].tolist() == [3, 13]
    assert row["reward"][-1].tolist() == [3, 103]
    assert row["reward_known"].all() and row["end_known"].all()
    assert row["terminated"][-1].item() == (flag == "T")
    assert row["truncated"][-1].item() == (flag == "X")
    assert "agent_ended" not in row
    with pytest.raises(ValueError, match="view_owners"):
        JointWindows(ds, tmp_path, config(view_owners=[1, 0]), split="train", length=3)
    with pytest.raises(ValueError, match="reset-inclusive"):
        JointWindows(ds, cache(tmp_path, 4, 2), cfg, split="train", length=3)


def test_v2_no_private_or_timing_fallback(tmp_path):
    ds = v2(tmp_path, state=False)
    assert ds.info["state_dim"] == 2  # legacy metadata counted privileged fields
    with pytest.raises(ValueError, match="state"):
        JointWindows(ds, None, config(), split="train", length=2)
    ep = ds.read_episode(0)
    ds.read_episode = lambda _: ep
    cfg = config(state_dim=0, view_owners=[0, 1])
    cache(tmp_path, 5, 2)
    ep.t_s[1] = ep.t_s[0]
    with pytest.raises(ValueError, match="positive dt"):
        JointWindows(ds, tmp_path, cfg, split="train", length=2)
    ep.t_s = None
    with pytest.raises(ValueError, match="t_s"):
        JointWindows(ds, tmp_path, cfg, split="train", length=2)
    ep.schema_version = 1
    with pytest.raises(ValueError, match="v2"):
        JointWindows(ds, tmp_path, cfg, split="train", length=2)


def test_invalid_gap_reset_and_short_ending(tmp_path):
    ds = v2(tmp_path, flags="..T.-...X.T")
    ep = ds.read_episode(0)
    ep.cont_action[4] = np.nan
    ep.disc_action[4] = -1
    ds.read_episode = lambda _: ep
    windows = JointWindows(ds, None, config(), split="train", length=3)
    assert windows.rows == [(9, 0), (9, 5), (9, 6), (9, 9)]
    assert windows.terminals == 2
    batch = next(iter(DataLoader(windows, batch_size=4)))
    assert "z" not in batch and batch["state"].shape == (4, 4, 2, 2)
    assert batch["valid"].dtype == torch.bool
    assert batch["disc"].dtype == torch.long and batch["cont"].isfinite().all()
    assert batch["valid"][-1].tolist() == [True, True, False]
    assert batch["terminated"][-1].tolist() == [False, True, False]
    assert batch["state"][-1, :, 0, 0].tolist() == [9, 10, 11, 0]
    assert batch["reward"][-1, 1].tolist() == [10, 110]
    for key in ("present", "eligible", "reward_known", "end_known"):
        assert not batch[key][-1, -1].any()
    with pytest.raises(ValueError, match="No usable"):
        JointWindows(ds, None, config(), split="val", length=3)
    with pytest.raises(ValueError, match="disc_names"):
        JointWindows(ds, None, config(disc_names=["turn"]), split="train", length=3)


def schema(**changes):
    xy = dict(name="xy", type="integer", units="cell", shape=(2,), visibility="public", bounds=(0, 4))
    return WorldSchema(
        **{
            "id": "contest/v1",
            "rules_id": "contest/v1",
            "agent_ids": ["b", "a"],
            "role": "runner",
            "codec_id": "controls/v1",
            "action_source": "applied",
            "actions": [
                dict(name="move", semantics="categorical", units="code", classes=3),
                dict(name="yaw", semantics="relative", units="degrees", bounds=(-10, 10)),
            ],
            "fields": [dict(scope="agent", **xy), dict(scope="entity", **xy)],
            "entity_ids": ["item"],
            "claim": True,
            "views": [
                dict(id="first", owner="a"),
                dict(id="map", owner="a"),
                dict(id="last", owner="b"),
            ],
            "clock": dict(source="simulation", max_dt_s=0.5),
            **changes,
        }
    )


def columns():
    return dict(
        sim_time_ns=10**18 + np.array([0, 125_000_000, 375_000_000]),
        sim_tick=np.array([0, 1, 3]),
        wall_time_ns=np.arange(3) * 500_000_000,
        present=np.array([[1, 1], [0, 1], [0, 1]], bool),
        eligible=np.array([[1, 0], [0, 1]], bool),
        action_known=np.array([[1, 0], [0, 1]], bool),
        state=np.array([[[0, 1], [1, 3]], [[np.nan, np.nan], [1, 3]], [[9, 9], [2, 3]]]),
        entities=np.array([[[2, 3]], [[2, 3]], [[np.nan, np.nan]]]),
        entity_exists=np.array([[1], [1], [0]], bool),
        view_known=np.array([[1, 1, 0], [1, 0, 1], [0, 1, 0]], bool),
        disc=np.array([[[1], [-1]], [[99], [2]]]),
        cont=np.array([[[2.0], [np.nan]], [[np.nan], [-2.0]]]),
        claim_target=np.array([[0], [2]]),
        reward=np.array([[5, 0], [np.nan, 1]]),
        reward_known=np.array([[1, 1], [0, 1]], bool),
        agent_ended=np.array([[1, 0], [0, 1]], bool),
        terminated=np.array([False, True]),
        truncated=np.array([False, False]),
    )


def write(root, spec, data, index=9, split="train"):
    return write_joint_episode(
        root,
        spec,
        data,
        episode_idx=index,
        split=split,
        match_id=f"match-{index}",
        start_family="seed-1",
    )


def test_dense_v3_roundtrip_masked_views_entities_and_exit(tmp_path):
    spec, data = schema(), columns()
    row = write(tmp_path, spec, data)
    ds = VidyaDataset(tmp_path)
    assert row == ds.episodes[0] and spec.digest == ds.info["schema_digest"]
    assert spec.view_owners == [1, 1, 0]
    cfg = config(entity_dim=2, view_owners=spec.view_owners)
    cache(tmp_path, 3, 3, missing=~data["view_known"])
    windows = JointWindows(ds, tmp_path, cfg, split="train", length=2)
    assert windows.clock_source == "simulation" and windows.schema == spec
    assert windows.rows == [(9, 0)] and windows.terminals == 1
    result = windows[0]
    assert result["z"].isfinite().all()
    assert result["z"][:, :, 0, 0].tolist() == [[0, 1, 0], [10, 0, 12], [0, 21, 0]]
    assert result["dt"].tolist() == [0.125, 0.25]
    assert result["claim_target"].tolist() == [[0], [2]]
    assert result["entities"][:, 0].tolist() == [[2, 3], [2, 3], [0, 0]]
    assert result["reward"].tolist() == [[5, 0], [0, 1]]
    assert result["disc"][:, :, 0].tolist() == [[1, 0], [0, 2]]
    assert result["cont"][:, :, 0].tolist() == [[2, 0], [0, -2]]
    for name in ("agent_ended", "entity_exists", "present", "eligible", "view_known", "reward_known"):
        np.testing.assert_array_equal(result[name], data[name])
    assert not result["state"][1:, 0].any()
    assert result["claim_known"].all() and result["agent_end_known"].all()
    with pytest.raises(ValueError, match="view_owners"):
        JointWindows(ds, tmp_path, config(view_owners=[0, 1, 1]), split="train", length=2)
    with pytest.raises(ValueError, match="crosses splits"):
        write(tmp_path, spec, data, index=12, split="val")
    assert VidyaDataset(tmp_path).episodes == [row]
    (tmp_path / row["data_file"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        JointWindows(ds, tmp_path, cfg, split="train", length=2)


@pytest.mark.parametrize("source,expected", [("ticks", [0.25, 0.5]), ("wall", [0.5, 0.5])])
def test_v3_clock_selection_optional_labels(tmp_path, source, expected):
    spec = schema(clock=ClockSpec(source=source, tick_period_ns=250_000_000))
    data = columns()
    for key in ("agent_ended", "reward", "reward_known", "claim_target"):
        del data[key]
    write(tmp_path, spec, data)
    result = JointWindows(VidyaDataset(tmp_path), None, config(entity_dim=2), split="train", length=2)[0]
    assert result["dt"].tolist() == expected and "z" not in result
    for key in ("reward_known", "agent_end_known", "claim_known"):
        assert not result[key].any()


def test_discrete_only_v3_batches_across_shards(tmp_path):
    spec = schema(actions=schema().actions[:1], views=())
    data = columns()
    del data["view_known"]
    data["cont"] = np.empty((2, 2, 0), np.float32)
    write(tmp_path, spec, data)
    del data["claim_target"]
    write(tmp_path, spec, data, index=15)
    cfg = config(entity_dim=2, cont_names=[], cont_dim=0)
    ds = VidyaDataset(tmp_path, split="train")
    windows = JointWindows(ds, None, cfg, split="train", length=4)
    assert windows.rows == [(9, 0), (15, 0)] and windows.terminals == 2
    batch = next(iter(DataLoader(windows, batch_size=2)))
    assert batch["cont"].shape == (2, 4, 2, 0)
    assert batch["entities"].shape == (2, 5, 1, 2)
    assert batch["claim_known"][:, :, 0].tolist() == [[True, True, False, False], [False] * 4]
    assert batch["reward"][:, 1, 1].tolist() == [1, 1]


@pytest.mark.parametrize(
    "field,index,value,error",
    [
        ("action_known", (0, 0), False, "eligible"),
        ("disc", (0, 0, 0), 3, "range"),
        ("cont", (0, 0, 0), 11, "bounds"),
        ("state", (0, 0, 0), 5, "bounds"),
        ("claim_target", (1, 0), 1, "eligible"),
        ("entity_exists", (0, 0), False, "births"),
        ("sim_tick", 2, 0, "Backwards"),
        ("sim_time_ns", 2, 10**18 + 10**9, "range"),
    ],
)
def test_v3_bad_records_fail_before_publication(tmp_path, field, index, value, error):
    data = columns()
    data[field][index] = value
    with pytest.raises(ValueError, match=error):
        write(tmp_path, schema(), data)
    assert not (tmp_path / "meta/episodes.jsonl").exists()


def test_simulator_opt_in_does_not_enable_private_or_missing_sources(tmp_path):
    fields = schema().model_dump()["fields"]
    for field in fields:
        field["visibility"] = "simulator"
    kwargs = dict(
        episode_idx=9, split="train", match_id="one", start_family="one:1",
        allow_simulator_fields=True,
    )
    for change in ({"visibility": "owner"}, {"input_source": "none"}, {"target_source": "none"}):
        spec = schema(fields=[fields[0], {**fields[1], **change}])
        with pytest.raises(ValueError, match="public observation"):
            write_joint_episode(tmp_path, spec, columns(), **kwargs)
    write_joint_episode(tmp_path, schema(fields=fields), columns(), **kwargs)
    ds = VidyaDataset(tmp_path)
    cfg = config(entity_dim=2)
    with pytest.raises(ValueError, match="public observation"):
        JointWindows(ds, None, cfg, split="train", length=2)
    windows = JointWindows(ds, None, cfg, split="train", length=2, allow_simulator_fields=True)
    assert windows[0]["state"][0, 0].tolist() == [0, 1]
    assert windows[0]["entities"][0, 0].tolist() == [2, 3]


def test_schema_permissions_and_split_identity(tmp_path):
    with pytest.raises(ValueError, match="view owner"):
        schema(views=[dict(id="cam", owner="unknown")])
    with pytest.raises(ValueError, match="Duplicate"):
        schema(agent_ids=["a", "a"])
    with pytest.raises(ValueError, match="tick_period"):
        schema(clock=dict(source="ticks"))
    fields = schema().model_dump()["fields"]
    fields[0]["visibility"] = "simulator"
    with pytest.raises(ValueError, match="public"):
        write(tmp_path, schema(fields=fields), columns())
    rows = [
        dict(episode_idx=7, split="val", match_id="a"),
        dict(episode_idx=1, split="val", match_id="a", branch_family="b"),
        dict(episode_idx=3, split="val", branch_family="b"),
    ]
    assert validate_splits(rows) == validate_splits(reversed(rows))
    rows[-1]["split"] = "train"
    with pytest.raises(ValueError, match="branch_family"):
        validate_splits(rows)
