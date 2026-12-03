"""Tests for `vidyagym.train` (space adapters, presets, SB3 PPO/MaskablePPO/RecurrentPPO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.train.schema import PRESETS, ModelSchema, resolve_model_schema
from vidyagym.train.wrappers import (
    VidyaActionAdapter,
    VidyaActionMasker,
    VidyaObsAdapter,
    symlog,
    wrap_for_sb3,
)


class _DictControlPixelEnv(gym.Env):
    """Minimal CS2-like env: pixels + nested unbounded state + Dict actions w/ active_controls."""

    def __init__(self, max_steps: int = 16) -> None:
        self.max_steps = max_steps
        self._step = 0
        self.observation_space = gym.spaces.Dict(
            {
                "pixels": gym.spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8),
                "state": gym.spaces.Dict(
                    {
                        "score": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                        "ammo": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
                    }
                ),
                "text": gym.spaces.Text(max_length=128),
            }
        )
        self.action_space = gym.spaces.Dict(
            {
                "w": gym.spaces.Discrete(2),
                "mouse_left": gym.spaces.Discrete(2),
                "yaw": gym.spaces.Discrete(5),
                "unused_key": gym.spaces.Discrete(2),
            }
        )
        self.active_controls = ("mouse_left", "yaw")
        self.noop_action = {"w": 0, "mouse_left": 0, "yaw": 2, "unused_key": 0}

    def _obs(self) -> dict[str, Any]:
        val = min(255, self._step * 10)
        return {
            "pixels": np.full((64, 64, 3), val, dtype=np.uint8),
            "state": {"score": np.float32(1e6 * self._step), "ammo": np.float32(30 - self._step)},
            "text": f"step {self._step} bots alive",
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._step = 0
        return self._obs(), {}

    def step(self, action: dict[str, int]):
        assert action["unused_key"] == 0
        assert action["w"] == 0
        self._step += 1
        reward = 1.0 if (action["mouse_left"] == 1 and action["yaw"] == 2) else 0.0
        truncated = self._step >= self.max_steps
        return self._obs(), reward, False, truncated, {"success": reward > 0}


class _MaskedTurnEnv(gym.Env):
    """Minimal Balatro/STS2-like env: Discrete actions + legal_actions mask."""

    def __init__(self, max_steps: int = 12) -> None:
        self.max_steps = max_steps
        self._step = 0
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {"hp": gym.spaces.Box(0, 100, shape=(), dtype=np.float32)}
                ),
                "text": gym.spaces.Text(max_length=64),
            }
        )
        self.action_space = gym.spaces.Discrete(4)

    def _legal(self) -> dict[str, tuple[int, str]]:
        return {"hit": (1, "Attack"), "defend": (3, "Block")}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._step = 0
        return {"state": {"hp": np.float32(50.0)}, "text": "combat"}, {
            "legal_actions": self._legal()
        }

    def step(self, action: int):
        assert int(action) in (1, 3), f"illegal action {action}"
        self._step += 1
        reward = 1.0 if int(action) == 1 else 0.1
        truncated = self._step >= self.max_steps
        return (
            {"state": {"hp": np.float32(50.0)}, "text": "combat"},
            reward,
            False,
            truncated,
            {"legal_actions": self._legal(), "success": self._step >= self.max_steps},
        )


def test_obs_and_action_adapters_filter_active_controls_and_symlog():
    env = _DictControlPixelEnv()
    wrapped = wrap_for_sb3(env, obs_mode="both", include_text=True, text_buckets=32)

    assert set(wrapped.observation_space.spaces) == {"pixels", "state", "text"}
    assert wrapped.observation_space["pixels"].shape == (3, 64, 64)
    assert wrapped.observation_space["state"].shape == (2,)
    assert wrapped.observation_space["text"].shape == (32,)

    # Only active_controls ("mouse_left", "yaw") should be exposed in MultiDiscrete!
    assert isinstance(wrapped.action_space, gym.spaces.MultiDiscrete)
    assert list(wrapped.action_space.nvec) == [2, 5]

    obs, _ = wrapped.reset(seed=0)
    assert obs["pixels"].shape == (3, 64, 64)
    assert np.all(np.isfinite(obs["state"]))
    obs2, rew, _, _, _ = wrapped.step(np.array([1, 2]))
    assert rew == 1.0
    # gym.spaces.Dict sorts keys alphabetically: ["ammo", "score"]
    assert obs2["state"][1] == pytest.approx(float(symlog(np.array([1e6]))[0]), rel=1e-4)


def test_action_masker_exposes_legal_actions_mask():
    env = _MaskedTurnEnv()
    wrapped = VidyaActionMasker(VidyaActionAdapter(VidyaObsAdapter(env, obs_mode="state")))
    wrapped.reset(seed=0)
    mask = wrapped.action_masks()
    assert mask.dtype == bool
    assert mask.tolist() == [False, True, False, True]


def test_schema_presets_and_auto_resolution():
    pix_env = wrap_for_sb3(_DictControlPixelEnv(), obs_mode="both")
    s_auto = resolve_model_schema("auto", obs_space=pix_env.observation_space, has_action_mask=False)
    assert s_auto.vision.encoder == "impala_cnn"
    assert s_auto.algo.name == "ppo"

    mask_env = wrap_for_sb3(_MaskedTurnEnv(), obs_mode="state")
    s_mask = resolve_model_schema(
        "auto", obs_space=mask_env.observation_space, has_action_mask=True
    )
    assert s_mask.vision.encoder == "none"
    assert s_mask.algo.name == "maskable_ppo"

    for name in PRESETS:
        schema = resolve_model_schema(name, obs_space=pix_env.observation_space)
        assert isinstance(schema, ModelSchema)


def _has_train_deps() -> bool:
    try:
        import sb3_contrib  # noqa: F401
        import stable_baselines3  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _has_train_deps(), reason="vidyagym[train] not installed")
def test_sb3_ppo_end_to_end_and_policy_reload(tmp_path: Path):
    from vidyagym.train import eval_checkpoint, load_policy, read_status, train

    out_dir = tmp_path / "run_ppo"
    status = train(
        "dummy/cs2",
        total_timesteps=64,
        obs_mode="both",
        arch="nature_cnn",
        n_steps=32,
        batch_size=16,
        eval_every=32,
        eval_episodes=2,
        baseline_episodes=2,
        device="cpu",
        out_dir=out_dir,
        env_factory=lambda: _DictControlPixelEnv(max_steps=8),
    )
    assert status["state"] == "completed"
    assert status["algo"] == "ppo"
    assert (out_dir / "best_model.zip").is_file()
    assert (out_dir / "last_model.zip").is_file()
    assert (out_dir / "status.json").is_file()
    assert (out_dir / "metrics.jsonl").is_file()
    assert read_status(out_dir)["step"] >= 64

    ev = eval_checkpoint(
        out_dir / "best_model.zip",
        episodes=2,
        device="cpu",
        env_factory=lambda: _DictControlPixelEnv(max_steps=8),
    )
    assert ev["episodes"] == 2

    # Reload via `vidyagym play --policy` adapter
    raw_env = _DictControlPixelEnv(max_steps=8)
    pol = load_policy(raw_env, path=out_dir / "best_model.zip", device="cpu")
    obs, _ = raw_env.reset(seed=0)
    act = pol(obs)
    assert set(act) == {"w", "mouse_left", "yaw", "unused_key"}
    assert act["unused_key"] == 0


@pytest.mark.skipif(not _has_train_deps(), reason="vidyagym[train] not installed")
def test_sb3_maskable_ppo_end_to_end(tmp_path: Path):
    from vidyagym.train import train

    out_dir = tmp_path / "run_maskable"
    status = train(
        "dummy/sts2",
        total_timesteps=64,
        obs_mode="state",
        arch="state_mlp",
        n_steps=32,
        batch_size=16,
        eval_every=64,
        eval_episodes=2,
        baseline_episodes=2,
        device="cpu",
        out_dir=out_dir,
        env_factory=lambda: _MaskedTurnEnv(max_steps=8),
    )
    assert status["state"] == "completed"
    assert status["algo"] == "maskable_ppo"
    lines = [json.loads(x) for x in (out_dir / "metrics.jsonl").read_text().splitlines() if x]
    assert any(r["kind"] == "rollout" for r in lines)


@pytest.mark.skipif(not _has_train_deps(), reason="vidyagym[train] not installed")
def test_teacher_bc_critic_warmup_ppo_end_to_end(tmp_path: Path):
    """Scripted teacher (using privileged info) -> Filtered BC -> Critic Warmup -> Forward-KL PPO."""
    from vidyagym.train import train

    class _PrivilegedTargetEnv(gym.Env):
        """Student sees state [target_dir], teacher reads info['target_action']."""

        active_controls = ("move", "fire")
        noop_action = {"move": 1, "fire": 0, "unused": 0}

        def __init__(self, max_steps: int = 10) -> None:
            self.max_steps = max_steps
            self.observation_space = gym.spaces.Dict(
                {"state": gym.spaces.Box(-2.0, 2.0, shape=(2,), dtype=np.float32)}
            )
            self.action_space = gym.spaces.Dict(
                {
                    "move": gym.spaces.Discrete(3),
                    "fire": gym.spaces.Discrete(2),
                    "unused": gym.spaces.Discrete(2),
                }
            )
            self._rng = np.random.default_rng(0)
            self._step = 0
            self._target_move = 0

        def _obs(self):
            vec = np.array([float(self._target_move - 1), 1.0], dtype=np.float32)
            return {"state": vec}

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._rng = np.random.default_rng(seed)
            self._step = 0
            self._target_move = int(self._rng.integers(0, 3))
            return self._obs(), {"target_move": self._target_move}

        def step(self, action):
            self._step += 1
            hit = int(action["move"] == self._target_move and action["fire"] == 1)
            reward = 1.0 if hit else -0.1
            self._target_move = int(self._rng.integers(0, 3))
            truncated = self._step >= self.max_steps
            return self._obs(), reward, False, truncated, {
                "target_move": self._target_move,
                "success": hit == 1,
            }

    def _teacher(_obs, info, _raw_env):
        return {"move": int(info["target_move"]), "fire": 1, "unused": 0}

    out_dir = tmp_path / "run_teacher_bc"
    status = train(
        "dummy/aim",
        total_timesteps=64,
        obs_mode="state",
        arch="state_mlp",
        n_steps=32,
        batch_size=16,
        eval_every=64,
        eval_episodes=4,
        baseline_episodes=4,
        teacher=_teacher,
        bc_episodes=8,
        bc_top_pct=0.5,
        bc_epochs=25,
        bc_lr=3e-3,
        critic_warmup_steps=64,
        kl_coef=0.05,
        device="cpu",
        out_dir=out_dir,
        env_factory=lambda: _PrivilegedTargetEnv(max_steps=10),
    )
    assert status["state"] == "completed"
    assert status["teacher_mean_return"] is not None and status["teacher_mean_return"] >= 9.0
    assert status["bc_eval_return"] is not None
    assert status["bc_eval_return"] > status["random_mean_return"] + 3.0
    assert status["lift_over_random"] > 3.0
    kinds = {json.loads(x)["kind"] for x in (out_dir / "metrics.jsonl").read_text().splitlines() if x}
    assert {"teacher", "bc", "bc_eval", "critic_warmup", "rollout"}.issubset(kinds)

