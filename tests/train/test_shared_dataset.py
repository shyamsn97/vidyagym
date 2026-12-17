"""Exercise the public recording, snapshot, and trainer boundaries without a game."""

import json
import shutil
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import vidyagym as vg
from vidyagym.data.policies import PolicyAdapter


class Counter(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Dict({"jump": gym.spaces.Discrete(2)})
        self.observation_space = gym.spaces.Dict({"state": gym.spaces.Discrete(20)})
        self.closed = False

    def observation(self):
        return dict(state=self.t, pixels=np.full((32, 32, 3), 20 * self.t, dtype=np.uint8))

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self.observation(), {"privileged": {"other": 100}}

    def step(self, action):
        self.t += 1
        return self.observation(), float(action["jump"]), self.t == 4, False, {"privileged": {"other": 99}}

    def close(self):
        self.closed = True


def scripted(obs):
    return {"jump": obs["state"] % 2}


def describe(step):
    return {"delta": step.next_obs["state"] - step.obs["state"], "before": step.info["privileged"]["other"]}


def test_caps_are_bound_at_reset_and_no_double_close(tmp_path):
    env = Counter()
    with vg.record(env, tmp_path, record_video=False, describe=describe) as rec:
        for i, (name, split) in enumerate([("one", "train"), ("two", "val")]):
            rec.begin_episode(policy=name, split=split)
            obs, _ = rec.reset(seed=i)
            for _ in range(i + 1):
                obs = rec.step(scripted(obs))[0]
    rec.close()
    ds = rec.dataset
    assert not env.closed
    assert vg.Dataset is vg.VidyaDataset
    assert [(e["policy_tag"], e["split"], e["length"]) for e in ds.episodes] == [
        ("one", "train", 1),
        ("two", "val", 2),
    ]
    assert ds.descriptors(1) == [{"delta": 1, "before": 100}, {"delta": 1, "before": 99}]
    assert ds.stats["state_mean"][0] == 0.5
    assert all(not e.done.any() for e in ds.iter_episodes())
    with pytest.raises(ValueError, match="filtered"):
        vg.Dataset(tmp_path, split="val").finalize()
    ds.validate().raise_for_errors()


def test_targets_and_callback_failure(tmp_path):
    env = Counter()
    ds = vg.collect(env, tmp_path / "train", policy=scripted, decisions=7, record_video=False)
    assert [r["length"] for r in ds.episodes] == [4, 3]
    assert ds.summary()["policies"] == {"scripted": 2}
    val = vg.collect(env, tmp_path / "val", policy=scripted, split="val", episodes=1, record_video=False)
    with pytest.raises(ValueError, match="training stats"):
        _ = val.stats
    with pytest.raises(ValueError, match="crosses splits"):
        vg.Dataset.merge([ds, val], out=tmp_path / "conflict")
    assert not (tmp_path / "conflict").exists()
    with pytest.raises(ValueError, match="Duplicate"):
        vg.Dataset.merge([ds, ds], out=tmp_path / "duplicate")
    with pytest.raises(ValueError, match="one target"):
        vg.collect(env, tmp_path, episodes=1, hours=1)
    with pytest.raises(ValueError, match="mix"):
        vg.collect(env, tmp_path, policy="teacher", policies={"idle": 1})
    with pytest.raises(ValueError, match="JSON scalars"):
        vg.collect(
            env,
            tmp_path / "abort",
            policy=scripted,
            episodes=1,
            record_video=False,
            describe=lambda step: {"bad": [step.action]},
        )
    assert not len(vg.Dataset(tmp_path / "abort"))


def test_policy_errors_are_not_retried():
    calls = []

    def broken(obs, info=None):
        calls.append(1)
        raise TypeError("inside policy")

    with pytest.raises(TypeError, match="inside policy"):
        PolicyAdapter(broken, Counter()).act({}, {})
    assert calls == [1]


def test_external_teacher_factory_and_time_cap(tmp_path):
    import hashlib

    factory = tmp_path / "variant.py"
    factory.write_text('def make_teacher(env):\n    return lambda obs: {"jump": 1}\n')
    batch = vg.collect(
        Counter(), tmp_path / "timed", policy=f"{factory}:make_teacher", hours=1e-15, record_video=False
    )
    assert batch.summary()["total_steps"] == 1
    assert batch.episodes[0]["policy_revision"] == hashlib.sha256(factory.read_bytes()).hexdigest()
    assert batch.episodes[0]["policy_tag"] == "variant"
    assert batch.episodes[0]["end_reason"] == "cap"
    assert batch.read_episode(0).reward[0, 0] == 1


def test_missing_requested_pixels_are_not_committed(tmp_path):
    class NoFrames(Counter):
        def observation(self):
            return {"state": self.t}

    with pytest.raises(ValueError, match="Missing RGB"):
        vg.collect(NoFrames(), tmp_path, policy=scripted, episodes=1)
    assert not len(vg.Dataset(tmp_path))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_shared_rgb_snapshot(tmp_path):
    pytest.importorskip("torch")
    from vidyagym.train import VidyaPolicy
    from vidyagym.train.dataset import PolicySamples
    from vidyagym.train.wm import TransitionWindows

    ds = vg.collect(Counter(), tmp_path / "a", policy=scripted, episodes=1, frame="32x32")
    with pytest.raises(ValueError, match="expert"):
        PolicySamples(ds)
    review = dict(
        episode_id=ds.episodes[0]["episode_id"],
        start=1,
        stop=3,
        label="expert",
        source="scripted",
        review_revision="fixture",
    )
    merged = vg.Dataset.merge([ds], out=tmp_path / "b", reviews=[review])
    assert merged.episodes[0]["episode_id"] == ds.episodes[0]["episode_id"]
    samples = PolicySamples(merged, history=3)
    assert len(samples) == 2
    np.testing.assert_array_equal(samples[0]["disc_action"], [1])
    np.testing.assert_allclose(samples[1]["pixels"][:, 0, 0, 0], [20, 20, 40], atol=3)
    assert set(samples[0]) == {"pixels", "disc_action", "cont_action"}
    policy = VidyaPolicy.from_dataset(merged, pixel_size=32, device="cpu")
    assert policy.fit(merged, epochs=1)["samples"] == 2
    policy.save(tmp_path / "policy.pt")
    policy = VidyaPolicy.load(tmp_path / "policy.pt", device="cpu")
    obs = {"pixels": samples[0]["pixels"][0], "state": [11, 12]}
    assert policy.act(obs) == policy.act(dict(obs, state=[44, 55]))

    config = SimpleNamespace(
        frame_hw=(32, 32), agent_ids=["agent_0"], disc_heads=[2], cont_dim=0, video_fps=10, state_dim=0
    )
    np.save(tmp_path / "ep_000000.npy", np.zeros((5, 1, 1, 64), np.float32))
    windows = TransitionWindows(merged, tmp_path, config, split="train", length=2)
    assert len(windows) == 3 and len(windows[2]["z"]) == 3
    np.testing.assert_array_equal(windows[2]["disc"][:, 0], [0, 1])
    assert windows[2]["terminated"][-1]
    (merged.root / merged.episodes[0]["data_file"]).write_bytes(b"partial")
    with pytest.raises(ValueError, match="checksum"):
        merged.validate().raise_for_errors()


def test_hub_round_trip_only_approved_payloads(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    ds = vg.collect(
        Counter(), tmp_path / "a", policy=scripted, episodes=1, describe=describe, record_video=False
    )
    (ds.root / "notes.txt").write_text("not part of snapshot")
    remote = tmp_path / "hub"

    class Hub:
        def __init__(self, token):
            pass

        def create_repo(self, **kw):
            assert kw["private"] and kw["repo_type"] == "dataset"

        def dataset_info(self, repo):
            return SimpleNamespace(private=True, sha="previous")

        def upload_folder(self, folder_path, **kw):
            shutil.copytree(folder_path, remote)
            return SimpleNamespace(oid="revision")

    def download(**kw):
        assert kw["revision"] == "revision"
        return str(remote)

    monkeypatch.setattr(hub, "HfApi", Hub)
    monkeypatch.setattr(hub, "snapshot_download", download)
    with pytest.raises(ValueError, match="subset"):
        vg.Dataset(ds.root, split="train").push_to_hub("test/game")
    assert ds.push_to_hub("test/game").endswith("/tree/revision")
    copy = vg.Dataset.from_hub("test/game", revision="revision")
    assert not (remote / "notes.txt").exists() and copy.descriptors(0) == []
    assert copy.read_episode(0).privileged.shape[-1] == 0
    np.testing.assert_array_equal(copy.read_episode(0).disc_action, ds.read_episode(0).disc_action)
    assert json.loads((remote / "meta/checksums.json").read_text())


def test_shards_resume(tmp_path, monkeypatch):
    from vidyagym.gym import api

    launches = []

    def factory(*args, **kwargs):
        launches.append(1)
        return Counter()

    monkeypatch.setattr(api, "make", factory)
    kwargs = dict(policy="random", decisions=6, resume=True, record_video=False)
    out = tmp_path / "job"
    ds = vg.collect("counter", out, **kwargs)
    assert ds.summary()["total_steps"] == 6
    assert len(vg.collect("counter", out, **kwargs)) == 2
    assert len(launches) == 1
    with pytest.raises(ValueError, match="differs"):
        vg.collect("counter", out, **dict(kwargs, decisions=5))


def test_two_processes_one_quota(tmp_path):
    settings = dict(
        workers=2, policy="random", decisions=5, max_steps=1, seed=30, record_video=False, resume=True
    )
    with pytest.raises(ValueError, match="isolated"):
        vg.collect("dummy/counter", tmp_path / "shared", worker_options=[{}, {}], **settings)
    ds = vg.collect(
        "dummy/counter", tmp_path / "parallel", worker_options=[{"slot": 0}, {"slot": 1}], **settings
    )
    assert [r["seed"] for r in ds.episodes] == list(range(30, 35))
    assert ds.summary()["total_steps"] == 5


def test_resume_after_interrupted_episode(tmp_path, monkeypatch):
    from vidyagym.gym import api

    seeds = []

    class Interrupted(Counter):
        def reset(self, *, seed, options=None):
            seeds.append(seed)
            return super().reset(seed=seed, options=options)

        def step(self, action):
            if len(seeds) == 2 and self.t == 1:
                raise RuntimeError("interrupted")
            return super().step(action)

    monkeypatch.setattr(api, "make", lambda *args, **kwargs: Interrupted())
    settings = dict(policy="random", seed=10, decisions=9, resume=True, record_video=False)
    with pytest.raises(RuntimeError, match="interrupted"):
        vg.collect("counter", tmp_path / "job", **settings)
    ds = vg.collect("counter", tmp_path / "job", **settings)
    assert seeds == [10, 11, 11, 12]
    assert [r["length"] for r in ds.episodes] == [4, 4, 1]


def test_manual_and_automatic_agree(tmp_path):
    env = Counter()
    ds = vg.collect(env, tmp_path / "auto", policy=scripted, seed=33, episodes=1, record_video=False)
    with vg.record(env, tmp_path / "manual", record_video=False) as rec:
        rec.begin_episode(policy="scripted")
        obs, _ = rec.reset(seed=33)
        for _ in range(4):
            obs = rec.step(scripted(obs))[0]
    a, b = ds.read_episode(0), rec.dataset.read_episode(0)
    for name in ("state", "disc_action", "reward", "terminated", "truncated", "valid"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    ds.info["disc_names"] = ["different_control"]
    with pytest.raises(ValueError, match="codec"):
        ds.validate().raise_for_errors()


def test_dual_clocks_and_speed_merge_cleanly(tmp_path):
    import time

    class TimedCounter(Counter):
        def __init__(self):
            super().__init__()
            self._speed = 1.0

        def reset(self, *, seed=None, options=None):
            self._speed = float((options or {}).get("speed", 1.0))
            obs, info = super().reset(seed=seed, options=options)
            return obs, {**info, "sim_t": 0.0}

        def step(self, action):
            time.sleep(0.01 / max(self._speed, 1.0))
            obs, rew, term, trunc, info = super().step(action)
            return obs, rew, term, trunc, {**info, "sim_t": self.t * 0.125}

    env = TimedCounter()
    ds_1x = vg.collect(env, tmp_path / "b1", policy=scripted, seed=1, episodes=1, fps=8, speed=1.0, record_video=False)
    ds_4x = vg.collect(env, tmp_path / "b4", policy=scripted, seed=2, episodes=1, fps=8, speed=4.0, record_video=False)
    ep1 = ds_1x.read_episode(0)
    ep4 = ds_4x.read_episode(0)
    assert ep1.wall_t_s is not None and ep4.wall_t_s is not None
    np.testing.assert_allclose(ep1.t_s, ep4.t_s)
    assert ds_4x.episodes[0]["speed"] == 4.0
    assert ds_4x.episodes[0]["achieved_speed"] > ds_1x.episodes[0]["achieved_speed"] * 1.5
    merged = vg.Dataset.merge([ds_1x, ds_4x], tmp_path / "merged")
    merged.validate().raise_for_errors()
    assert len(merged) == 2
