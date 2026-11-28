"""Live tests against the real game through the bridge (`pytest -m live`)."""

import pytest

import vidyagym
from vidyagym.gym.qualification import qualify
from vidyagym_minecraft.plugin import plugin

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


def test_configured_course_is_built():
    kwargs = {"platforms": 4, "origin": (40, 120, 40), "block": ["glass", "oak_planks"],
              "effects": {"jump_boost": 1}, "time": 18000, "hide_hud": True, "yaw": 0.0}
    env = vidyagym.make(ENVIRONMENT, task_kwargs=kwargs)
    try:
        observation, info = env.reset(seed=4)
        task = env.unwrapped.task
        state = observation["state"]
        assert task.start_matches(state) is True
        assert abs(float(state["y"]) - 121.0) < 0.01
        assert abs(float(state["yaw"])) < 0.5
    finally:
        env.close()
