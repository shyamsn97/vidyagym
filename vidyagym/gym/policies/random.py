"""Uniform random policies."""

import gymnasium as gym

from .base import Policy


def random_policy(env: gym.Env) -> Policy:
    """A uniformly random valid action (respecting `action_mask` / `legal_actions` if present)."""

    sampler = getattr(env, "sample_action", None)
    sample = sampler if callable(sampler) else env.action_space.sample
    return lambda observation: sample()
