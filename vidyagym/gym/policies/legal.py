"""Policies based on a task's declared legal actions."""

import random
from collections.abc import Callable
from typing import Any

import gymnasium as gym

from .base import Policy


def legal_actions(
    env: gym.Env, observation: Any
) -> dict[str, tuple[Any, str]] | None:
    """The task's legal actions in the action space `env` accepts."""

    task = env.unwrapped.task
    method = getattr(task, "legal_actions", None)
    if not callable(method):
        return None
    moves = method(observation)
    encode = _encoder(env)
    return {move: (encode(action), text) for move, (action, text) in moves.items()}


def _encoder(env: gym.Env) -> Callable[[Any], Any]:
    try:
        return env.get_wrapper_attr("encode")
    except AttributeError:
        return lambda action: action


def legal_policy(env: gym.Env, seed: int | None = None) -> Policy:
    """A uniformly random legal action, else any action."""

    chooser = random.Random(seed)

    def act(observation: Any) -> Any:
        moves = legal_actions(env, observation)
        if not moves:
            sampler = getattr(env, "sample_action", None)
            return sampler() if callable(sampler) else env.action_space.sample()
        return moves[chooser.choice(sorted(moves))][0]

    return act

