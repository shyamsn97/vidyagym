"""`vidyagym.make` returns a real gymnasium.Env in every observation mode.

Gymnasium's `check_env` also wants identical step info for the same seed; real-time info carries
timing measurements, so the structural part is checked (determinism is `deterministic_trace`)."""

import warnings

import gymnasium as gym
import pytest

import vidyagym
from vidyagym.qualification.runner import check_env_structure


@pytest.mark.parametrize("obs_mode", ["both", "pixels", "text", "state"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_check_env(obs_mode, wrapped):
    env = vidyagym.make("dummy/counter", obs_mode=obs_mode, render_mode="rgb_array")
    if wrapped:
        env = gym.wrappers.RecordEpisodeStatistics(env)
    try:
        assert isinstance(env.unwrapped, vidyagym.VidyaEnv)
        with warnings.catch_warnings():
            warnings.filterwarnings("error")
            warnings.filterwarnings("ignore", message=".*different from the unwrapped.*")
            warnings.filterwarnings("ignore", message=".*not having a spec.*")
            check_env_structure(env)
    finally:
        env.close()


def test_env_methods():
    env = vidyagym.make("dummy/counter", render_mode="rgb_array")
    try:
        assert isinstance(env, gym.Env)
        assert env.metadata["render_fps"] > 0
        observation, info = env.reset(seed=0)
        assert observation in env.observation_space
        assert isinstance(info, dict)
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert observation in env.observation_space
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        frame = env.render()
        assert frame is not None and frame.shape[2] == 3
    finally:
        env.close()
        env.close()
