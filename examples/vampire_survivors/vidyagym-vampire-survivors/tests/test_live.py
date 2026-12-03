"""Live tests against the real game through the bridge (`pytest -m live`)."""

import pytest

import vidyagym
from vidyagym.gym.qualification import qualify
from vidyagym_vampire_survivors.plugin import plugin

pytestmark = pytest.mark.live
ENVIRONMENT = f"{plugin.descriptor.id}/{next(iter(plugin.descriptor.tasks))}"


def test_rollout():
    env = vidyagym.make(ENVIRONMENT)
    try:
        observation, info = env.reset(seed=0)
        assert observation in env.observation_space
        for _ in range(20):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert observation in env.observation_space
            if terminated or truncated:
                break
    finally:
        env.close()


def test_qualifies():
    report = qualify(ENVIRONMENT, validity=False)
    assert report.passed, report.model_dump()
