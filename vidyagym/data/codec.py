"""Zero-PyTorch action-space codec and numeric state flattener shared by `vidyagym.data` and `vidyagym.train`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.gym.input_space import STANDARD_CONTROLS

_STANDARD_CONTROL_ORDER: dict[str, int] = {k: i for i, k in enumerate(STANDARD_CONTROLS)}


def _canonical_dict_keys(keys: Any) -> list[Any]:
    """Order dict keys by `STANDARD_CONTROLS` first (locking `w,a,s,d...` & `yaw,pitch`), then alphabetically."""
    n_std = len(_STANDARD_CONTROL_ORDER)
    return sorted(keys, key=lambda k: (_STANDARD_CONTROL_ORDER.get(str(k), n_std), str(k)))


def _flatten_numeric(value: Any, out: list[float]) -> None:
    if value is None or isinstance(value, str):
        return
    if isinstance(value, (bool, np.bool_)):
        out.append(1.0 if value else 0.0)
    elif isinstance(value, (int, float, np.number)):
        f = float(value)
        out.append(f if np.isfinite(f) else 0.0)
    elif isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_:
            arr = np.nan_to_num(value.astype(np.float32).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
            out.extend(arr.tolist())
    elif isinstance(value, Mapping):
        for k in sorted(value.keys(), key=str):
            _flatten_numeric(value[k], out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _flatten_numeric(item, out)


@dataclass(frozen=True)
class _LeafSpec:
    path: tuple[str, ...]
    kind: str  # "discrete" | "multidiscrete" | "multibinary" | "box"
    sizes: tuple[int, ...]
    start: int = 0
    low: tuple[float, ...] = ()
    high: tuple[float, ...] = ()
    shape: tuple[int, ...] = ()
    dtype: str = "float32"


class ActionCodec:
    """Flatten/unflatten any single-agent Gymnasium action space into discrete + continuous heads."""

    def __init__(self, space: gym.Space):
        self.leaves: list[_LeafSpec] = []
        self._walk(space, ())
        self._rebuild_meta()

    def _rebuild_meta(self) -> None:
        self.disc_heads: tuple[int, ...] = tuple(
            n for leaf in self.leaves if leaf.kind != "box" for n in leaf.sizes
        )
        self.cont_dim: int = sum(leaf.sizes[0] for leaf in self.leaves if leaf.kind == "box")
        d_names: list[str] = []
        c_names: list[str] = []
        for leaf in self.leaves:
            base = ".".join(leaf.path) if leaf.path else leaf.kind
            if leaf.kind != "box":
                if len(leaf.sizes) == 1:
                    d_names.append(base)
                else:
                    d_names.extend(f"{base}[{i}]" for i in range(len(leaf.sizes)))
            else:
                n = leaf.sizes[0]
                if n == 1:
                    c_names.append(base)
                else:
                    c_names.extend(f"{base}[{i}]" for i in range(n))
        self.disc_names: tuple[str, ...] = tuple(d_names)
        self.cont_names: tuple[str, ...] = tuple(c_names)

    def _walk(self, space: gym.Space, path: tuple[str, ...]) -> None:
        if isinstance(space, gym.spaces.Dict):
            for k in _canonical_dict_keys(space.spaces.keys()):
                self._walk(space.spaces[k], (*path, k))
        elif isinstance(space, gym.spaces.Discrete):
            self.leaves.append(_LeafSpec(path, "discrete", (int(space.n),), start=int(space.start)))
        elif isinstance(space, gym.spaces.MultiDiscrete):
            self.leaves.append(_LeafSpec(path, "multidiscrete", tuple(int(n) for n in space.nvec)))
        elif isinstance(space, gym.spaces.MultiBinary):
            n = int(np.prod(space.shape))
            self.leaves.append(_LeafSpec(path, "multibinary", (2,) * n, shape=tuple(space.shape)))
        elif isinstance(space, gym.spaces.Box):
            n = int(np.prod(space.shape))
            lo = np.where(np.isfinite(space.low), space.low, -1.0).astype(np.float32).ravel()
            hi = np.where(np.isfinite(space.high), space.high, 1.0).astype(np.float32).ravel()
            self.leaves.append(
                _LeafSpec(
                    path,
                    "box",
                    (n,),
                    low=tuple(lo.tolist()),
                    high=tuple(hi.tolist()),
                    shape=tuple(space.shape),
                    dtype=str(space.dtype),
                )
            )
        else:
            raise TypeError(f"Unsupported action space leaf: {type(space).__name__}")

    def encode(self, action: Any) -> tuple[np.ndarray, np.ndarray]:
        disc: list[int] = []
        cont: list[float] = []
        for leaf in self.leaves:
            val = action
            for key in leaf.path:
                val = val[key]
            if leaf.kind == "discrete":
                disc.append(int(np.clip(int(val) - leaf.start, 0, leaf.sizes[0] - 1)))
            elif leaf.kind == "multidiscrete":
                arr = np.asarray(val, dtype=np.int64).ravel()
                for x, sz in zip(arr, leaf.sizes):
                    disc.append(int(np.clip(int(x), 0, sz - 1)))
            elif leaf.kind == "multibinary":
                arr = (np.asarray(val).ravel() > 0).astype(np.int64)
                disc.extend(int(x) for x in arr)
            elif leaf.kind == "box":
                arr = np.asarray(val, dtype=np.float32).ravel()
                lo, hi = np.asarray(leaf.low, np.float32), np.asarray(leaf.high, np.float32)
                cont.extend(np.clip(arr, lo, hi).tolist())
        return np.asarray(disc, dtype=np.int64), np.asarray(cont, dtype=np.float32)

    def decode(self, disc: np.ndarray, cont: np.ndarray) -> Any:
        di, ci = 0, 0
        root: Any = {}
        for leaf in self.leaves:
            if leaf.kind == "discrete":
                val: Any = int(disc[di]) + leaf.start
                di += 1
            elif leaf.kind == "multidiscrete":
                k = len(leaf.sizes)
                val = np.asarray(disc[di : di + k], dtype=np.int64)
                di += k
            elif leaf.kind == "multibinary":
                k = len(leaf.sizes)
                val = np.asarray(disc[di : di + k], dtype=np.int8).reshape(leaf.shape)
                di += k
            else:
                k = leaf.sizes[0]
                lo, hi = np.asarray(leaf.low, np.float32), np.asarray(leaf.high, np.float32)
                val = (
                    np.clip(np.asarray(cont[ci : ci + k], np.float32), lo, hi)
                    .reshape(leaf.shape)
                    .astype(leaf.dtype)
                )
                ci += k
            if not leaf.path:
                return val
            cur = root
            for key in leaf.path[:-1]:
                cur = cur.setdefault(key, {})
            cur[leaf.path[-1]] = val
        return root

    def to_dict(self) -> list[dict[str, Any]]:
        return [leaf.__dict__ for leaf in self.leaves]

    @classmethod
    def from_dict(cls, data: list[dict[str, Any]]) -> ActionCodec:
        obj = cls.__new__(cls)
        obj.leaves = [
            _LeafSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
            for d in data
        ]
        obj._rebuild_meta()
        return obj


def single_agent_action_space(env: gym.Env) -> tuple[tuple[str, ...], gym.Space]:
    agents = tuple(getattr(env.unwrapped, "agents", ("agent_0",)))
    if isinstance(env.action_space, gym.spaces.Dict) and all(a in env.action_space.spaces for a in agents):
        return agents, env.action_space.spaces[agents[0]]
    return agents, env.action_space
