"""Reusable anti-policy-bias policy wrappers for world-model & offline-RL data collection."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.env import default_action
from vidyagym.gym.policies.loader import load_policy, load_teacher


def _perturb_action(
    action: Any, space: gym.Space, rng: np.random.Generator, *, epsilon: float, cont_std: float
) -> Any:
    """Apply ε-randomization to discrete controls and Gaussian jitter to continuous controls."""
    if isinstance(space, gym.spaces.Dict) and isinstance(action, Mapping):
        return {
            k: _perturb_action(action[k], space.spaces[k], rng, epsilon=epsilon, cont_std=cont_std)
            for k in space.spaces
        }
    if isinstance(space, gym.spaces.Box):
        arr = np.asarray(action, dtype=np.float32).copy()
        lo = np.where(np.isfinite(space.low), space.low, -1.0).astype(np.float32)
        hi = np.where(np.isfinite(space.high), space.high, 1.0).astype(np.float32)
        scale = np.maximum(hi - lo, 1e-3) * 0.5
        noise = rng.normal(0.0, cont_std, size=arr.shape).astype(np.float32) * scale
        return np.clip(arr + noise, lo, hi).astype(space.dtype)
    if isinstance(space, gym.spaces.Discrete):
        if rng.random() < epsilon:
            return int(rng.integers(space.start, space.start + space.n))
        return int(action)
    if isinstance(space, gym.spaces.MultiBinary):
        arr = np.asarray(action, dtype=np.int8).copy()
        flip = rng.random(arr.shape) < epsilon
        arr[flip] = 1 - arr[flip]
        return arr.astype(space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete):
        arr = np.asarray(action, dtype=np.int64).copy()
        for idx, n in np.ndenumerate(space.nvec):
            if rng.random() < epsilon:
                arr[idx] = int(rng.integers(0, int(n)))
        return arr.astype(space.dtype)
    return action


def _arity(fn, maximum):
    """Bind once: a TypeError inside user code must not repeat a decision."""
    try:
        signature = inspect.signature(fn)
    except (ValueError, TypeError):
        return maximum
    for n in range(maximum, -1, -1):
        try:
            signature.bind(*([None] * n))
        except TypeError:
            continue
        return n
    raise TypeError(f"Unsupported policy signature: {signature}")


class PolicyAdapter:
    """Uniform callable wrapper around any VidyaGym Policy, teacher callable, or user fn(obs) -> action."""

    def __init__(self, obj: Any, env: gym.Env) -> None:
        from .writer import source_hash

        self._obj = obj
        self._env = env
        self.revision = source_hash(getattr(obj, "teacher_source", obj))
        self._act = getattr(obj, "act", obj)
        self._n = _arity(self._act, 2 if hasattr(obj, "act") else 3)
        self._reset = getattr(obj, "reset", None)
        self._reset_n = _arity(self._reset, 2) if callable(self._reset) else 0

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        if callable(self._reset):
            self._reset(*(obs, info)[2 - self._reset_n :])

    def act(self, obs: Any, info: dict[str, Any]) -> Any:
        return self._act(*(obs, info, self._env)[: self._n])


class NoisyPolicy:
    """Wraps any base policy with ε-random discrete flips, continuous Gaussian jitter, and action dropout."""

    def __init__(
        self,
        base: Any,
        env: gym.Env,
        *,
        epsilon: float = 0.15,
        cont_std: float = 0.25,
        dropout_prob: float = 0.10,
        seed: int = 0,
    ) -> None:
        self.base = PolicyAdapter(base, env)
        self.env = env
        self.epsilon = float(epsilon)
        self.cont_std = float(cont_std)
        self.dropout_prob = float(dropout_prob)
        self.rng = np.random.default_rng(seed)
        self._noop = getattr(env, "noop_action", None) or default_action(env.action_space)

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self.base.reset(obs, info)

    def act(self, obs: Any, info: dict[str, Any]) -> Any:
        if self.rng.random() < self.dropout_prob:
            return self._noop
        act = self.base.act(obs, info)
        return _perturb_action(
            act, self.env.action_space, self.rng, epsilon=self.epsilon, cont_std=self.cont_std
        )


class IdleBurstPolicy:
    """Random exploration interleaved with 1–3 step null-action bursts (WDDQ Appendix D hygiene)."""

    def __init__(self, env: gym.Env, *, idle_prob: float = 0.35, max_burst: int = 3, seed: int = 0) -> None:
        self.env = env
        self.idle_prob = float(idle_prob)
        self.max_burst = max(int(max_burst), 1)
        self.rng = np.random.default_rng(seed)
        self._noop = getattr(env, "noop_action", None) or default_action(env.action_space)
        self._burst_left = 0

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self._burst_left = 0

    def act(self, obs: Any, info: dict[str, Any]) -> Any:
        if self._burst_left > 0:
            self._burst_left -= 1
            return self._noop
        if self.rng.random() < self.idle_prob:
            self._burst_left = int(self.rng.integers(0, self.max_burst))
            return self._noop
        return self.env.action_space.sample()


def policy_revision(spec):
    """Pin the supplied factory file, not the shared class it may return."""
    location, sep, _ = str(spec).partition("?")[0].partition(":")
    if sep and not location.endswith(".py"):
        module = importlib.util.find_spec(location)
        if not module or not module.origin:
            return None
        location = module.origin
    path = Path(location).expanduser()
    if path.suffix not in {".py", ".pt"} or not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_named_policy(
    spec: str | Path | Callable[..., Any] | Any,
    env: gym.Env,
    *,
    env_id: str = "",
    seed: int = 0,
) -> PolicyAdapter:
    """Resolve 'teacher', 'noisy_teacher', 'random', 'idle', a checkpoint path, or a callable."""
    if not isinstance(spec, (str, Path)):
        return PolicyAdapter(spec, env)

    name = str(spec)
    if name == "teacher":
        fn = load_teacher("auto", env_id or "env", env)
        return PolicyAdapter(fn, env)
    if name == "noisy_teacher":
        fn = load_teacher("auto", env_id or "env", env)
        return PolicyAdapter(NoisyPolicy(fn, env, seed=seed), env)
    if name == "idle":
        return PolicyAdapter(IdleBurstPolicy(env, seed=seed), env)
    if name == "random":
        return PolicyAdapter(load_policy("random", env), env)
    actor = PolicyAdapter(load_policy(name, env), env)
    actor.revision = policy_revision(name) or actor.revision
    return actor
