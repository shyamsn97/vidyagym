"""Uniform random policies."""

import gymnasium as gym

from .base import Policy


def random_policy(env: gym.Env) -> Policy:
    """A uniformly random action from the whole action space."""

    return lambda observation: env.action_space.sample()

