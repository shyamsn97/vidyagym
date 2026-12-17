"""Canonical universal keyboard + mouse/camera action space for multi-game training.

Every VidyaGym environment uses this action space by default (unless a plugin opts into a custom
action space, e.g. for turn-based card or strategy games):

- Physical keyboard keys (`STANDARD_KEYBOARD_KEYS`), each `Discrete(2)` held for the step.
- Mouse buttons (`STANDARD_MOUSE_BUTTONS`), each `Discrete(2)` held for the step.
- Relative camera / mouse look axes (`yaw`, `pitch`) as scalar `Box`es in degrees per step,
  automatically discretized by `DiscreteActions` (11 mu-law bins by default, with 0 centered).

Because every default environment exposes the exact same action keys and shapes, a single
multi-game policy can train across games without per-game action-space adapters. Per-game active
subsets are declared via `input.active_controls` in `vidyagym.yaml` for qualification and optional
masking while keeping the policy-facing space uniform.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import gymnasium as gym
import numpy as np

InputMode = Literal["host", "bridge", "hybrid"]

STANDARD_KEYBOARD_KEYS: tuple[str, ...] = (
    "w",
    "a",
    "s",
    "d",
    "space",
    "shift",
    "ctrl",
    "alt",
    "tab",
    "esc",
    "enter",
    "e",
    "q",
    "r",
    "f",
    "g",
    "c",
    "x",
    "z",
    "v",
    "b",
    "1",
    "2",
    "3",
    "4",
    "5",
    "up",
    "down",
    "left",
    "right",
)

STANDARD_MOUSE_BUTTONS: tuple[str, ...] = (
    "mouse_left",
    "mouse_right",
    "mouse_middle",
)

STANDARD_CAMERA_AXES: tuple[str, ...] = ("yaw", "pitch")
STANDARD_CURSOR_AXES: tuple[str, ...] = ("cursor_x", "cursor_y", "scroll")
STANDARD_CURSOR_MODE: tuple[str, ...] = ("cursor_mode",)

STANDARD_KEYS: tuple[str, ...] = STANDARD_KEYBOARD_KEYS + STANDARD_MOUSE_BUTTONS
STANDARD_CONTROLS: tuple[str, ...] = (
    STANDARD_KEYS + STANDARD_CAMERA_AXES + STANDARD_CURSOR_MODE + STANDARD_CURSOR_AXES
)
CORE_STANDARD_CONTROLS: tuple[str, ...] = (
    "w",
    "a",
    "s",
    "d",
    "space",
    "mouse_left",
    "yaw",
    "pitch",
)
CORE_CURSOR_CONTROLS: tuple[str, ...] = (
    "cursor_mode",
    "cursor_x",
    "cursor_y",
    "mouse_left",
    "mouse_right",
    "scroll",
)

DEFAULT_YAW_RANGE: tuple[float, float] = (-30.0, 30.0)
DEFAULT_PITCH_RANGE: tuple[float, float] = (-15.0, 15.0)
DEFAULT_SCROLL_RANGE: tuple[float, float] = (-10.0, 10.0)


class InputConfigError(ValueError):
    """Invalid `input:` configuration in `vidyagym.yaml` or `make()`."""


def standard_action_space(
    *,
    yaw_range: tuple[float, float] = DEFAULT_YAW_RANGE,
    pitch_range: tuple[float, float] = DEFAULT_PITCH_RANGE,
    scroll_range: tuple[float, float] = DEFAULT_SCROLL_RANGE,
) -> gym.spaces.Dict:
    """Build the canonical unified keyboard + mouse + relative `(yaw, pitch)` + absolute cursor space.

    - `cursor_mode = 0`: pointer-locked 3D mode (relative `yaw`, `pitch` look deltas).
    - `cursor_mode = 1`: absolute 2D/UI computer-use mode (`cursor_x`, `cursor_y` in `[0, 1]`
      normalized inside the game window, compatible with Dexter-1 / CUA / strategy & management UIs).
    """

    yaw_low, yaw_high = float(yaw_range[0]), float(yaw_range[1])
    pitch_low, pitch_high = float(pitch_range[0]), float(pitch_range[1])
    scroll_low, scroll_high = float(scroll_range[0]), float(scroll_range[1])
    if yaw_low >= yaw_high:
        raise InputConfigError(f"yaw_range low ({yaw_low}) must be below high ({yaw_high})")
    if pitch_low >= pitch_high:
        raise InputConfigError(
            f"pitch_range low ({pitch_low}) must be below high ({pitch_high})"
        )
    if scroll_low >= scroll_high:
        raise InputConfigError(
            f"scroll_range low ({scroll_low}) must be below high ({scroll_high})"
        )
    return gym.spaces.Dict(
        {
            **{key: gym.spaces.Discrete(2) for key in STANDARD_KEYS},
            "yaw": gym.spaces.Box(yaw_low, yaw_high, shape=(), dtype=np.float32),
            "pitch": gym.spaces.Box(pitch_low, pitch_high, shape=(), dtype=np.float32),
            "cursor_mode": gym.spaces.Discrete(2),
            "cursor_x": gym.spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
            "cursor_y": gym.spaces.Box(0.0, 1.0, shape=(), dtype=np.float32),
            "scroll": gym.spaces.Box(scroll_low, scroll_high, shape=(), dtype=np.float32),
        }
    )


def standard_noop_action() -> dict[str, Any]:
    """The do-nothing action for `STANDARD_ACTION_SPACE`."""

    return {
        **{key: 0 for key in STANDARD_KEYS},
        "yaw": 0.0,
        "pitch": 0.0,
        "cursor_mode": 0,
        "cursor_x": 0.5,
        "cursor_y": 0.5,
        "scroll": 0.0,
    }


STANDARD_ACTION_SPACE: gym.spaces.Dict = standard_action_space()
STANDARD_NOOP_ACTION: dict[str, Any] = standard_noop_action()


def is_standard_action_space(space: gym.Space) -> bool:
    """True when `space` is a `Dict` whose keys match `STANDARD_CONTROLS`."""

    return isinstance(space, gym.spaces.Dict) and set(space.spaces) == set(
        STANDARD_CONTROLS
    )


@dataclass(frozen=True)
class InputConfig:
    """How VidyaGym delivers actions to the game (`input:` in `vidyagym.yaml`).

    - `host`: VidyaGym's built-in OS input driver sends keyboard, mouse buttons, and relative
      `yaw`/`pitch` mouse deltas directly to the game window on the host (default for
      `STANDARD_ACTION_SPACE`). The game bridge only needs to ack `act` (or omit input logic).
    - `bridge`: Actions are forwarded over TCP to the game bridge (default when a plugin declares
      a custom `action_space`, e.g. turn-based card/UI games or lockstep simulations).
    - `hybrid`: Both host OS input and bridge `act` receive the action.
    """

    mode: InputMode = "host"
    active_controls: tuple[str, ...] = ()
    mouse_counts_per_deg: float = 15.0
    invert_yaw: bool = False
    invert_pitch: bool = False
    focus_on_reset: bool = True
    center_cursor: bool = True
    cursor_mode: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("host", "bridge", "hybrid"):
            raise InputConfigError(
                f"input.mode must be 'host', 'bridge', or 'hybrid', got {self.mode!r}"
            )
        if self.mouse_counts_per_deg <= 0:
            raise InputConfigError(
                f"input.mouse_counts_per_deg must be positive, got {self.mouse_counts_per_deg!r}"
            )
        if self.mode == "host":
            unknown = set(self.active_controls) - set(STANDARD_CONTROLS)
            if unknown:
                raise InputConfigError(
                    f"input.active_controls contains unknown standard control(s): "
                    f"{sorted(unknown)}"
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, default_mode: InputMode = "host") -> InputConfig:
        base = cls(mode=default_mode)
        return base.replace(data or {})

    def replace(self, data: dict[str, Any]) -> InputConfig:
        known = {f.name for f in fields(self)}
        unknown = set(data) - known
        if unknown:
            raise InputConfigError(f"unknown input fields: {sorted(unknown)}")
        updates = dict(data)
        if "active_controls" in updates and updates["active_controls"] is not None:
            raw = updates["active_controls"]
            if isinstance(raw, str) or not hasattr(raw, "__iter__"):
                raise InputConfigError("input.active_controls must be a list of control names")
            updates["active_controls"] = tuple(str(item) for item in raw)
        return replace(self, **updates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "active_controls": list(self.active_controls),
            "mouse_counts_per_deg": self.mouse_counts_per_deg,
            "invert_yaw": self.invert_yaw,
            "invert_pitch": self.invert_pitch,
            "focus_on_reset": self.focus_on_reset,
            "center_cursor": self.center_cursor,
            "cursor_mode": self.cursor_mode,
        }


def _noop_index_for_discrete(sub: gym.spaces.Discrete, noop_val: Any) -> int:
    start = int(sub.start)
    if noop_val is not None:
        try:
            idx = int(np.asarray(noop_val).reshape(-1)[0]) - start
            if 0 <= idx < int(sub.n):
                return idx
        except (TypeError, ValueError):
            pass
    return 0


def _mask_for_subspace(
    sub: gym.Space,
    *,
    allowed: Any,
    noop_val: Any = None,
) -> np.ndarray:
    """Build a 1D `int8` `0/1` mask for one action key subspace."""

    if isinstance(sub, gym.spaces.Discrete):
        n = int(sub.n)
        if isinstance(allowed, bool):
            if allowed:
                return np.ones(n, dtype=np.int8)
            mask = np.zeros(n, dtype=np.int8)
            mask[_noop_index_for_discrete(sub, noop_val)] = 1
            return mask
        arr = np.asarray(allowed, dtype=np.int8).reshape(-1)
        if arr.shape != (n,):
            raise ValueError(f"discrete action mask expected length {n}, got shape {arr.shape}")
        mask = (arr != 0).astype(np.int8)
        if not mask.any():
            mask[_noop_index_for_discrete(sub, noop_val)] = 1
        return mask

    # Continuous Box or other subspace: scalar [1] = active, [0] = locked to noop
    is_active = bool(np.any(allowed)) if not isinstance(allowed, bool) else allowed
    return np.asarray([1 if is_active else 0], dtype=np.int8)


def build_action_mask(
    space: gym.Space,
    *,
    noop: Any = None,
    active_controls: Iterable[str] | None = None,
    raw_mask: Any = None,
) -> dict[str, np.ndarray] | None:
    """Build a canonical `{control: int8 0/1 mask}` dict for a `Dict` action space.

    - `raw_mask` (from optional `task.action_mask(observation)`) may be:
      - `None`: fall back to `active_controls` (returns `None` if neither is set).
      - an iterable of control names currently active (e.g. `["w", "a", "s", "d", "yaw"]`), or
      - a mapping `{control: bool | 0/1 sequence}` specifying per-control availability.
    - Every key in `space` always has at least one legal choice (falling back to `noop`).
    """

    if not isinstance(space, gym.spaces.Dict):
        return None
    noop_dict = noop if isinstance(noop, Mapping) else {}
    static_active = tuple(active_controls or ())

    if raw_mask is None:
        if not static_active:
            return None
        active_set = set(static_active)
        return {
            key: _mask_for_subspace(
                sub, allowed=(key in active_set), noop_val=noop_dict.get(key)
            )
            for key, sub in space.spaces.items()
        }

    if isinstance(raw_mask, Mapping):
        default_active = set(static_active) if static_active else set(space.spaces)
        result: dict[str, np.ndarray] = {}
        for key, sub in space.spaces.items():
            if key in raw_mask:
                spec = raw_mask[key]
            else:
                spec = key in default_active
            result[key] = _mask_for_subspace(sub, allowed=spec, noop_val=noop_dict.get(key))
        return result

    if isinstance(raw_mask, str) or not hasattr(raw_mask, "__iter__"):
        raise ValueError(
            "task.action_mask(obs) must return None, an iterable of active control names, "
            "or a dict mapping control names to bools or 0/1 masks"
        )
    active_set = {str(item) for item in raw_mask}
    return {
        key: _mask_for_subspace(
            sub, allowed=(key in active_set), noop_val=noop_dict.get(key)
        )
        for key, sub in space.spaces.items()
    }


def adapt_action_mask(
    space: gym.Space,
    mask: Mapping[str, np.ndarray] | None,
    *,
    noop: Any = None,
) -> dict[str, np.ndarray] | None:
    """Adapt an inner action mask (e.g. scalar `[1]`/`[0]` Box masks) to a discretized space."""

    if mask is None or not isinstance(space, gym.spaces.Dict):
        return None
    noop_dict = noop if isinstance(noop, Mapping) else {}
    adapted: dict[str, np.ndarray] = {}
    for key, sub in space.spaces.items():
        raw = mask.get(key)
        if raw is None:
            adapted[key] = _mask_for_subspace(sub, allowed=True, noop_val=noop_dict.get(key))
            continue
        arr = np.asarray(raw, dtype=np.int8).reshape(-1)
        if isinstance(sub, gym.spaces.Discrete):
            if arr.shape == (int(sub.n),):
                adapted[key] = _mask_for_subspace(sub, allowed=arr, noop_val=noop_dict.get(key))
            else:
                adapted[key] = _mask_for_subspace(
                    sub, allowed=bool(arr.any()), noop_val=noop_dict.get(key)
                )
        else:
            adapted[key] = _mask_for_subspace(
                sub, allowed=bool(arr.any()), noop_val=noop_dict.get(key)
            )
    return adapted


def active_controls_from_mask(
    space: gym.Space,
    mask: Mapping[str, np.ndarray] | None,
    *,
    noop: Any = None,
) -> tuple[str, ...]:
    """Return control names that currently allow at least one non-noop choice under `mask`."""

    if mask is None or not isinstance(space, gym.spaces.Dict):
        return ()
    noop_dict = noop if isinstance(noop, Mapping) else {}
    active: list[str] = []
    for key, sub in space.spaces.items():
        arr = mask.get(key)
        if arr is None:
            active.append(key)
            continue
        flat = np.asarray(arr, dtype=np.int8).reshape(-1)
        if isinstance(sub, gym.spaces.Discrete):
            noop_idx = _noop_index_for_discrete(sub, noop_dict.get(key))
            has_other = any(
                int(flat[i]) != 0 for i in range(min(len(flat), int(sub.n))) if i != noop_idx
            )
            if has_other:
                active.append(key)
        elif bool(flat.any()):
            active.append(key)
    return tuple(active)


def sample_masked_action(
    space: gym.Space,
    *,
    action_mask: Mapping[str, np.ndarray] | None = None,
    noop: Any = None,
) -> Any:
    """Sample a valid action from `space` respecting `action_mask` (if present)."""

    if action_mask is None or not isinstance(space, gym.spaces.Dict):
        return space.sample()
    noop_dict = noop if isinstance(noop, Mapping) else {}
    rng = space.np_random
    out: dict[str, Any] = {}
    for key, sub in space.spaces.items():
        arr = action_mask.get(key)
        if arr is None:
            out[key] = sub.sample()
            continue
        flat = np.asarray(arr, dtype=np.int8).reshape(-1)
        if isinstance(sub, gym.spaces.Discrete):
            valid = np.flatnonzero(flat[: int(sub.n)])
            if len(valid) == 0:
                choice = _noop_index_for_discrete(sub, noop_dict.get(key))
            else:
                choice = int(valid[int(rng.integers(len(valid)))])
            out[key] = np.int64(int(sub.start) + choice)
        elif isinstance(sub, gym.spaces.Box):
            if bool(flat.any()):
                out[key] = sub.sample()
            elif key in noop_dict:
                out[key] = np.asarray(noop_dict[key], dtype=sub.dtype).reshape(sub.shape)
            else:
                out[key] = np.clip(np.zeros(sub.shape), sub.low, sub.high).astype(sub.dtype)
        else:
            out[key] = sub.sample() if bool(flat.any()) else noop_dict.get(key, sub.sample())
    return out


__all__ = [
    "CORE_CURSOR_CONTROLS",
    "CORE_STANDARD_CONTROLS",
    "DEFAULT_PITCH_RANGE",
    "DEFAULT_SCROLL_RANGE",
    "DEFAULT_YAW_RANGE",
    "InputConfig",
    "InputConfigError",
    "InputMode",
    "STANDARD_ACTION_SPACE",
    "STANDARD_CAMERA_AXES",
    "STANDARD_CONTROLS",
    "STANDARD_CURSOR_AXES",
    "STANDARD_CURSOR_MODE",
    "STANDARD_KEYBOARD_KEYS",
    "STANDARD_KEYS",
    "STANDARD_MOUSE_BUTTONS",
    "STANDARD_NOOP_ACTION",
    "active_controls_from_mask",
    "adapt_action_mask",
    "build_action_mask",
    "is_standard_action_space",
    "sample_masked_action",
    "standard_action_space",
    "standard_noop_action",
]
