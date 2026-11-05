"""Policies for `vidyagym play --policy`: a factory `factory(env)` returns `act(observation)`.

A spec is a built-in name (`random`, `legal`, `jev`), `module:factory`, or `path/to/file.py:factory`.
Keep a package's own policies outside `src/`: recordings are tied to a hash of the package's
Python, so a policy under `src/` would invalidate them whenever it changes.
"""

from __future__ import annotations

import importlib
import importlib.util
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym

Policy = Callable[[Any], Any]

BUILTIN = {
    "random": "vidyagym.policies:random_policy",
    "legal": "vidyagym.policies:legal_policy",
    "jev": "vidyagym.policies.jev:jev",
}


def load_policy(spec: str, env: gym.Env) -> Policy:
    """The policy `spec` names, built for `env`."""

    target = BUILTIN.get(spec, spec)
    location, sep, name = target.rpartition(":")
    if not sep or not location or not name:
        raise ValueError(
            f"policy {spec!r}: expected one of {sorted(BUILTIN)}, module:factory, "
            "or path/to/file.py:factory"
        )
    if location.endswith(".py"):
        path = Path(location).resolve()
        module_spec = importlib.util.spec_from_file_location(f"_vidyagym_policy_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"policy {spec!r}: cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    factory = getattr(module, name, None)
    if not callable(factory):
        raise ValueError(f"policy {spec!r}: {location} has no callable {name!r}")
    return factory(env)


def legal_actions(env: gym.Env, observation: Any) -> dict[str, tuple[Any, str]] | None:
    """The task's legal actions for `observation` (`Task.legal_actions`), in the action space
    `env` takes; None when the task declares none."""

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


def random_policy(env: gym.Env) -> Policy:
    """A uniformly random action from the whole action space."""

    return lambda observation: env.action_space.sample()


def legal_policy(env: gym.Env, seed: int | None = None) -> Policy:
    """A uniformly random legal action (`Task.legal_actions`), else any action."""

    chooser = random.Random(seed)

    def act(observation: Any) -> Any:
        moves = legal_actions(env, observation)
        if not moves:
            return env.action_space.sample()
        return moves[chooser.choice(sorted(moves))][0]

    return act


__all__ = ["BUILTIN", "Policy", "legal_actions", "legal_policy", "load_policy", "random_policy"]
