"""Convert between Gymnasium values and JSON-compatible wire values."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class BridgeProtocolError(RuntimeError):
    """The bridge sent something that does not follow the protocol."""


def to_wire(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_wire(item) for item in value]
    return value


def from_wire(value: Any, space: gym.Space, where: str = "state") -> Any:
    """Shape a JSON value into a member of ``space``."""

    try:
        if isinstance(space, gym.spaces.Dict):
            if not isinstance(value, dict):
                raise BridgeProtocolError(f"{where}: expected an object")
            missing = set(space.spaces) - set(value)
            if missing:
                raise BridgeProtocolError(f"{where}: missing keys {sorted(missing)}")
            return {
                key: from_wire(value[key], subspace, f"{where}.{key}")
                for key, subspace in space.spaces.items()
            }
        if isinstance(space, gym.spaces.Tuple):
            return tuple(
                from_wire(item, subspace, f"{where}[{index}]")
                for index, (item, subspace) in enumerate(
                    zip(value, space.spaces, strict=True)
                )
            )
        if isinstance(space, gym.spaces.Discrete):
            return np.int64(value)
        if isinstance(space, gym.spaces.Box):
            return np.asarray(value, dtype=space.dtype).reshape(space.shape)
        if isinstance(space, (gym.spaces.MultiDiscrete, gym.spaces.MultiBinary)):
            return np.asarray(value, dtype=space.dtype).reshape(space.shape)
        if isinstance(space, gym.spaces.Text):
            return str(value)
    except BridgeProtocolError:
        raise
    except (TypeError, ValueError) as exc:
        raise BridgeProtocolError(f"{where}: {exc}") from exc
    return value


__all__ = ["BridgeProtocolError", "from_wire", "to_wire"]
