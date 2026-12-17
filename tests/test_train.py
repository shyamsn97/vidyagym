"""Tests for pure-PyTorch `vidyagym.train` (ActionCodec, TraceDataset, BC, PPO, 1-agent & N-agent)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.train.dataset import TraceDataset
from vidyagym.train.policy import ActionCodec


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def test_action_codec_roundtrip_dict_space():
    space = gym.spaces.Dict(
        {
            "move": gym.spaces.MultiDiscrete([3, 3]),
            "fire": gym.spaces.Discrete(2),
            "aim": gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
            "flags": gym.spaces.MultiBinary(2),
        }
    )
    codec = ActionCodec(space)
    assert codec.disc_heads == (2, 2, 2, 3, 3)
    assert codec.cont_dim == 2

    sample = {
        "move": np.array([2, 1], dtype=np.int64),
        "fire": 1,
        "aim": np.array([0.25, -0.75], dtype=np.float32),
        "flags": np.array([1, 0], dtype=np.int8),
    }
    disc, cont = codec.encode(sample)
    decoded = codec.decode(disc, cont)
    assert decoded["fire"] == 1
    assert np.array_equal(decoded["move"], sample["move"])
    assert np.allclose(decoded["aim"], sample["aim"])
    assert np.array_equal(decoded["flags"], sample["flags"])

    reloaded = ActionCodec.from_dict(codec.to_dict())
    assert reloaded.disc_heads == codec.disc_heads
    assert reloaded.cont_dim == codec.cont_dim


def test_trace_dataset_loads_multi_agent_frames_npz(tmp_path: Path):
    trace_path = tmp_path / "demo.json"
    npz_path = tmp_path / "demo.frames.npz"
    f0 = np.full((16, 16, 3), 50, dtype=np.uint8)
    f1 = np.full((16, 16, 3), 200, dtype=np.uint8)
    np.savez_compressed(npz_path, h0=f0, h1=f1)

    lines = [
        {"type": "header", "environment": "test/two"},
        {
            "type": "reset",
            "observation": {"ct_0": {"state": {"hp": 100}}, "t_0": {"state": {"hp": 80}}},
            "frames": {"ct_0": "h0", "t_0": "h1"},
        },
        {
            "type": "step",
            "action": {"ct_0": 1, "t_0": 0},
            "reward": {"ct_0": 1.0, "t_0": -1.0},
            "terminated": True,
            "truncated": False,
            "observation": {"ct_0": {"state": {"hp": 100}}, "t_0": {"state": {"hp": 0}}},
            "frames": {"ct_0": "h0", "t_0": "h1"},
        },
    ]
    trace_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    ds = TraceDataset.from_traces([trace_path], ActionCodec(gym.spaces.Discrete(2)), pixel_size=8)
    assert len(ds) == 2
    assert ds[0]["pixels"].shape == (3, 8, 8)
    assert ds[0]["disc_action"].tolist() == [1]
    assert ds[1]["disc_action"].tolist() == [0]


class _TwoAgentPixelEnv(gym.Env):
    """Tiny 2-agent pixel+state env where action==1 always wins."""

    agents = ("ct_0", "t_0")

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Dict(
            {
                aid: gym.spaces.Dict(
                    {
                        "pixels": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8),
                        "state": gym.spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32),
                    }
                )
                for aid in self.agents
            }
        )
        self.action_space = gym.spaces.Dict(
            {aid: gym.spaces.Dict({"move": gym.spaces.Discrete(3), "fire": gym.spaces.Discrete(2)}) for aid in self.agents}
        )
        self._step = 0

    def _obs(self) -> dict[str, Any]:
        return {
            "ct_0": {"pixels": np.full((16, 16, 3), 40 + self._step * 10, dtype=np.uint8), "state": np.array([1.0, float(self._step)], dtype=np.float32)},
            "t_0": {"pixels": np.full((16, 16, 3), 180 - self._step * 10, dtype=np.uint8), "state": np.array([-1.0, float(self._step)], dtype=np.float32)},
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._step = 0
        return self._obs(), {"ct_0": {"pixels_live": True}, "t_0": {"pixels_live": True}}

    def step(self, action: dict[str, Any]):
        self._step += 1
        rewards = {
            aid: (1.0 if action[aid]["move"] == 2 and action[aid]["fire"] == 1 else -0.5)
            for aid in self.agents
        }
        done = self._step >= 5
        term = {aid: done for aid in self.agents}
        term["__all__"] = done
        trunc = {aid: False for aid in self.agents}
        trunc["__all__"] = False
        info = {"ct_0": {"pixels_live": True}, "t_0": {"pixels_live": True}, "success": all(r > 0 for r in rewards.values())}
        return self._obs(), rewards, term, trunc, info


@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_bc_ppo_save_reload_and_eval_multi_agent(tmp_path: Path):
    from vidyagym.gym.policies.loader import load_policy
    from vidyagym.train import VidyaPolicy, collect_teacher_demos, evaluate_policy, train_bc, train_ppo

    env = _TwoAgentPixelEnv()
    obs0, _ = env.reset(seed=1001)
    policy = VidyaPolicy.for_env(env, obs0, hidden=32, pixel_size=16, device="cpu")

    def teacher(obs, info, raw_env):
        return {aid: {"move": 2, "fire": 1} for aid in raw_env.agents}

    samples, teacher_rets = collect_teacher_demos(env, teacher, policy, seeds=(1001, 1002))
    assert len(samples) == 20  # 2 episodes * 5 steps * 2 agents
    assert all(r == 5.0 for r in teacher_rets)

    bc_res = train_bc(policy, samples, epochs=35, batch_size=10, lr=5e-3)
    assert bc_res["final_loss"] < bc_res["initial_loss"]

    ppo_res = train_ppo(
        env,
        policy,
        seeds=(1101,),
        epochs=2,
        batch_size=10,
        critic_warmup_epochs=2,
        ref_kl=0.05,
    )
    assert ppo_res["samples"] == 10
    assert ppo_res["param_delta_l2"] > 0.0

    ckpt = policy.save(tmp_path / "policy.pt")
    reloaded = VidyaPolicy.load(ckpt, device="cpu")
    eval_res = evaluate_policy(env, reloaded, seeds=(9001, 9002), deterministic=True)
    assert eval_res["episodes"] == 2
    assert eval_res["mean_return"] > 0.0

    # Also verify `load_policy(".../policy.pt", env)` works for `vidyagym play`
    choose = load_policy(str(ckpt), env)
    act = choose(obs0, {})
    assert set(act.keys()) == {"ct_0", "t_0"}


def test_collect_action_repeat_and_fps_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vidyagym.data.collect import collect
    import vidyagym.gym.api as gym_api

    class _StandardAimEnv(gym.Env):
        agents = ("agent_0",)

        def __init__(self) -> None:
            self.observation_space = gym.spaces.Dict(
                {
                    "pixels": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8),
                    "state": gym.spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32),
                }
            )
            # Deliberately insert keys in scrambled order to verify canonical STANDARD_CONTROLS lock
            self.action_space = gym.spaces.Dict(
                {
                    "pitch": gym.spaces.Box(-15.0, 15.0, shape=(), dtype=np.float32),
                    "d": gym.spaces.Discrete(2),
                    "yaw": gym.spaces.Box(-30.0, 30.0, shape=(), dtype=np.float32),
                    "w": gym.spaces.Discrete(2),
                    "mouse_left": gym.spaces.Discrete(2),
                }
            )
            self._step = 0
            self.received_actions: list[dict[str, Any]] = []

        def _obs(self) -> dict[str, Any]:
            return {
                "pixels": np.full((16, 16, 3), 50 + self._step * 5, dtype=np.uint8),
                "state": np.array([1.0, float(self._step)], dtype=np.float32),
            }

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
            super().reset(seed=seed)
            self._step = 0
            return self._obs(), {}

        def step(self, action: dict[str, Any]):
            self.received_actions.append(dict(action))
            self._step += 1
            done = self._step >= 6
            return self._obs(), 1.0, done, False, {}

    env = _StandardAimEnv()
    seen_make_kwargs: dict[str, Any] = {}

    def fake_make(env_id, **kwargs):
        seen_make_kwargs.update(kwargs)
        return env

    monkeypatch.setattr(gym_api, "make", fake_make)

    calls = {"n": 0}

    def counting_policy(obs, info):
        calls["n"] += 1
        return {
            "w": 1,
            "d": 0,
            "mouse_left": 1,
            "yaw": np.asarray(20.0, dtype=np.float32),
            "pitch": np.asarray(-8.0, dtype=np.float32),
        }

    ds = collect(
        "fake/aim_env",
        tmp_path / "ds",
        episodes=2,
        policies={"custom": 1.0},
        policy_objects={"custom": counting_policy},
        fps=60,
        action_repeat=4,
        record_video=False,
        seed=100,
    )
    assert seen_make_kwargs["fps"] == 60.0
    # 2 episodes * 6 steps with action_repeat=4 -> policy queried at steps 0, 4 -> 2 calls/ep = 4
    assert calls["n"] == 4
    assert ds.info["fps"] == 60
    assert ds.info["action_repeat"] == 4
    # Canonical STANDARD_CONTROLS order locked: w before d before mouse_left; yaw before pitch!
    assert ds.info["disc_names"] == ["w", "d", "mouse_left"]
    assert ds.info["cont_names"] == ["yaw", "pitch"]
    # Relative camera deltas divided by action_repeat=4 while held keys stay 1!
    for act in env.received_actions:
        assert act["w"] == 1
        assert act["mouse_left"] == 1
        assert np.isclose(float(act["yaw"]), 5.0)
        assert np.isclose(float(act["pitch"]), -2.0)


def test_forensics_camera_thrash_detection():
    from collections import Counter
    from vidyagym.gym.qualification.forensics import _compute_forensics

    thrashing = [{"agent_0": {"yaw": 25.0 if i % 2 == 0 else -25.0, "pitch": 0.0}} for i in range(20)]
    smooth = [{"agent_0": {"yaw": 3.0, "pitch": 0.5}} for _ in range(20)]

    f_bad = _compute_forensics(
        env_id="test/env",
        agents=("agent_0",),
        steps=20,
        totals={"agent_0": 0.0},
        success=False,
        truncated=False,
        action_log=thrashing,
        event_counts=Counter(),
        declared_controls=("w", "yaw", "pitch"),
    )
    f_ok = _compute_forensics(
        env_id="test/env",
        agents=("agent_0",),
        steps=20,
        totals={"agent_0": 0.0},
        success=False,
        truncated=False,
        action_log=smooth,
        event_counts=Counter(),
        declared_controls=("w", "yaw", "pitch"),
    )
    assert f_bad["aim_stats"]["yaw"]["thrash_detected"] is True
    assert f_ok["aim_stats"]["yaw"]["thrash_detected"] is False


