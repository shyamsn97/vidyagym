"""No GPU, weights, recordings, or game installation required."""

import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

# ruff: noqa: E402 -- Skip before importing modules that require optional dependencies.
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from vidyagym.data.codec import ActionCodec
from vidyagym.gym.input_space import STANDARD_ACTION_SPACE as SPACE, STANDARD_NOOP_ACTION as NOOP
from vidyagym.train.vla.actions import ActionSpec
from vidyagym.train.vla.cache import extract, read_cache
from vidyagym.train.vla.data import project, read_clip
from vidyagym.train.vla.fit import fit, predict, restore
from vidyagym.train.vla.history import History, windows
from vidyagym.train.vla.metrics import baselines
from vidyagym.train.vla.policy import PixelPolicy

SPEC = ActionSpec(("w", "a", "space"), ("yaw", "pitch"), (14.0, 8.25))


def fixture():
    info = dict(
        frame_hw=[2, 2],
        view_ids=["agent_0"],
        env_id="test",
        decision_hz=8,
        disc_names=["space", "a", "w", "d"],
        cont_names=["pitch", "cursor_x", "yaw"],
    )
    ep = SimpleNamespace(
        n_transitions=8,
        n_obs=9,
        episode_idx=1,
        seed=123,
        split="train",
        policy_tag="teacher",
        schema_version=2,
        agent_ids=["agent_0"],
        valid=np.ones(8, bool),
        done=np.zeros(8, bool),
        pixels=np.broadcast_to(np.arange(9, dtype=np.uint8)[:, None, None, None, None], (9, 1, 2, 2, 3)),
        disc_action=np.array([[i >> 2, i >> 1 & 1, i & 1, 0] for i in range(8)])[:, None],
        cont_action=np.array([[i - 4, 0.5, -i] for i in range(8)])[:, None],
        t_s=np.arange(9) / 8,
    )
    return ep, info


def test_alignment_and_codec():
    ep, info = fixture()
    clip = project(ep, info, SPEC)
    np.testing.assert_array_equal(clip.rgb[:, 0, 0, 0], np.arange(8))
    np.testing.assert_array_equal(clip.held[3], [1, 1, 0])
    np.testing.assert_array_equal(clip.degrees[3], [-3, -1])
    action = SPEC.decode(clip.held[3], clip.degrees[3], SPACE, NOOP)
    assert action["cursor_x"] == action["cursor_y"] == 0.5
    assert action["scroll"] == action["cursor_mode"] == 0
    codec = ActionCodec(SPACE)
    d, c = codec.encode(action)
    h, a = SPEC.targets(dict(disc_names=codec.disc_names, cont_names=codec.cont_names), d[None], c[None])
    np.testing.assert_array_equal(h[0], clip.held[3])
    np.testing.assert_array_equal(a[0], clip.degrees[3])
    base = baselines(SPEC, clip.held, clip.degrees)["repeat"]
    assert (base["exact"], base["changes"], base["change_hits"]) == (1, 7, 0)


def test_shared_clip_requires_review_not_teacher_tag(tmp_path):
    from vidyagym import Dataset

    ds = Dataset(tmp_path)
    episode, info = fixture()
    ds.info.update(info, action_repeat=1)
    row = dict(episode_idx=1, episode_id="sample")
    ds.episodes.append(row)
    ds.read_episode = lambda idx, load_video: episode
    with pytest.raises(ValueError, match="expert reviews"):
        read_clip(ds, 1, SPEC, env_id="test", hz=8)
    recorded = read_clip(ds, 1, SPEC, env_id="test", hz=8, labels="recorded")
    row["reviews"] = [dict(start=0, stop=8, label="expert", source="fixture", review_revision="v1")]
    expert = read_clip(ds, 1, SPEC, env_id="test", hz=8)
    assert expert.source["episode_id"] == "sample"
    assert expert.source["labels"] == "expert"
    np.testing.assert_array_equal(recorded.rgb, expert.rgb)


@pytest.mark.parametrize("bad", ["valid", "early_done", "video", "timestamp", "inactive", "nan", "duplicate"])
def test_reject_invalid_episode(bad):
    ep, info = fixture()
    if bad == "valid":
        ep.valid[4] = False
    elif bad == "early_done":
        ep.done[2] = True
    elif bad == "video":
        ep.pixels = ep.pixels[:-1]
    elif bad == "timestamp":
        ep.t_s[3] = ep.t_s[2]
    elif bad == "inactive":
        ep.disc_action[1, 0, -1] = 1
    elif bad == "nan":
        ep.cont_action[0, 0, 0] = np.nan
    else:
        info["disc_names"][0] = "w"
    with pytest.raises(ValueError):
        project(ep, info, SPEC)


@pytest.mark.parametrize("k", [1, 4])
def test_stream_matches_windows(k):
    history = History(k)
    x = torch.arange(24).reshape(8, 3)
    for start in (0, 4, 7):
        history.reset()
        live = torch.cat([history.push(v[None]) for v in x[start:]])
        torch.testing.assert_close(live, windows(x[start:], k))
        torch.testing.assert_close(live[0], x[start].expand(k, -1))
        torch.testing.assert_close(live[:, -1], x[start:])


class FakeEncoder:
    device = torch.device("cpu")
    config = {"width": 8}

    def __init__(self):
        self.model = torch.nn.Identity()

    def fingerprint(self):
        return "fake"

    def prepare(self, rgb):
        return torch.tensor(rgb[:, 0, 0, 0], dtype=torch.long)

    def forward(self, pixels):
        return torch.eye(8)[pixels]

    def encode(self, rgb):
        return self.forward(self.prepare(rgb))


def test_fit_and_replay(tmp_path):
    clip = project(*fixture(), SPEC)
    cache, run, encoder = tmp_path / "cache", tmp_path / "adapter", FakeEncoder()
    extract(clip, SPEC, encoder, cache, batch=3)
    _, x, _, _ = read_cache(cache, SPEC)
    torch.testing.assert_close(x, torch.eye(8))
    assert fit(cache, run, SPEC, start=0, stop=8, history=4, steps=500, device="cpu", center=True)
    config, heads = restore(run, SPEC, "cpu")
    policy = PixelPolicy(encoder, heads, SPEC, config, gym.spaces.Dict({"agent_0": SPACE}), {"agent_0": NOOP})
    held, degrees = predict(heads, windows(x, 4))
    for state in (0, 123):
        policy.reset()
        for i, rgb in enumerate(clip.rgb):
            obs = {"agent_0": {"pixels": rgb, "state": state}}
            output = policy.act(obs, {"reward": state, "privileged": object()})["agent_0"]
            np.testing.assert_array_equal([output[k] for k in SPEC.buttons], held[i])
            np.testing.assert_allclose([output[k] for k in SPEC.axes], degrees[i], atol=1e-5)
    config["history"] = 2
    (run / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Incompatible"):
        restore(run, SPEC, "cpu")
    (cache / "cache.json").write_text((cache / "cache.json").read_text().replace("fake", "other"))
    with pytest.raises(ValueError, match="Incompatible"):
        read_cache(cache, SPEC)
