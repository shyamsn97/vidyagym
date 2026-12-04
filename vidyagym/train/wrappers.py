"""Universal Gymnasium space adapters for Stable-Baselines3 & sb3-contrib.

Normalizes any `vidyagym.make(...)` environment — `Dict` observations (`pixels`, nested `state`,
`text`), `Dict`-of-`Discrete` actions with `active_controls`, and `legal_actions` / `action_mask`
— into clean SB3-compatible spaces with zero per-game glue.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np


def symlog(x: np.ndarray) -> np.ndarray:
    """DreamerV3-style symlog compression for unbounded game counters."""
    clean = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    return np.sign(clean) * np.log1p(np.abs(clean))


def _flat_dim(space: gym.Space) -> int:
    if isinstance(space, gym.spaces.Box):
        return int(np.prod(space.shape)) if space.shape else 1
    if isinstance(space, gym.spaces.Discrete):
        return 1
    if isinstance(space, gym.spaces.MultiDiscrete):
        return int(len(space.nvec))
    if isinstance(space, gym.spaces.MultiBinary):
        return int(np.prod(space.shape)) if space.shape else int(space.n)
    if isinstance(space, gym.spaces.Dict):
        return sum(_flat_dim(sub) for sub in space.spaces.values())
    if isinstance(space, gym.spaces.Tuple):
        return sum(_flat_dim(sub) for sub in space.spaces)
    return 0


def _flatten_value(space: gym.Space, value: Any) -> np.ndarray:
    if isinstance(space, gym.spaces.Dict):
        parts = [
            _flatten_value(sub, value.get(k) if isinstance(value, Mapping) else None)
            for k, sub in space.spaces.items()
        ]
        return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
    if isinstance(space, gym.spaces.Tuple):
        parts = [
            _flatten_value(sub, value[i] if value is not None and i < len(value) else None)
            for i, sub in enumerate(space.spaces)
        ]
        return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
    dim = _flat_dim(space)
    if dim == 0:
        return np.zeros((0,), dtype=np.float32)
    if value is None:
        return np.zeros((dim,), dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size < dim:
        arr = np.pad(arr, (0, dim - arr.size))
    elif arr.size > dim:
        arr = arr[:dim]
    return arr


def hash_text_bow(text: str, buckets: int = 256) -> np.ndarray:
    """Deterministic hashed bag-of-tokens + bigrams (zero tokenizer downloads)."""
    vec = np.zeros((buckets,), dtype=np.float32)
    if not text:
        return vec
    tokens = text.lower().split()
    for i, tok in enumerate(tokens):
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % buckets] += 1.0
        if i + 1 < len(tokens):
            bi = f"{tok}_{tokens[i + 1]}"
            hb = int.from_bytes(
                hashlib.blake2b(bi.encode("utf-8"), digest_size=4).digest(), "little"
            )
            vec[hb % buckets] += 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class VidyaObsAdapter(gym.ObservationWrapper):
    """Normalizes VidyaGym Dict observations for SB3 `MultiInputPolicy`."""

    def __init__(
        self,
        env: gym.Env,
        *,
        obs_mode: str = "auto",
        include_text: bool = False,
        text_buckets: int = 256,
        symlog_state: bool = True,
    ) -> None:
        super().__init__(env)
        self.obs_mode = obs_mode
        self.include_text = include_text
        self.text_buckets = text_buckets
        self.symlog_state = symlog_state

        raw = env.observation_space
        self._is_dict = isinstance(raw, gym.spaces.Dict)
        self._raw_state_space: gym.Space | None = None
        self._channels_first = False

        spaces: dict[str, gym.Space] = {}
        if self._is_dict:
            has_pixels = "pixels" in raw.spaces and isinstance(raw.spaces["pixels"], gym.spaces.Box)
            has_state = "state" in raw.spaces and _flat_dim(raw.spaces["state"]) > 0
            has_text = "text" in raw.spaces

            want_pixels = (
                has_pixels and obs_mode in ("auto", "pixels", "both")
            )
            want_state = (
                has_state and obs_mode in ("auto", "state", "both")
            )
            if obs_mode == "pixels" and not has_pixels:
                raise ValueError("obs_mode='pixels' requested, but env has no 'pixels' observation")
            if obs_mode == "state" and not has_state:
                raise ValueError("obs_mode='state' requested, but env has no numeric 'state' observation")
            if not want_pixels and not want_state:
                # Fallback: flatten whatever numeric keys exist.
                if has_state:
                    want_state = True
                elif has_pixels:
                    want_pixels = True

            if want_pixels:
                pbox = raw.spaces["pixels"]
                assert isinstance(pbox, gym.spaces.Box)
                if len(pbox.shape) == 3 and pbox.shape[2] in (1, 3, 4):
                    self._channels_first = True
                    h, w, c = pbox.shape
                    spaces["pixels"] = gym.spaces.Box(
                        low=0, high=255, shape=(c, h, w), dtype=np.uint8
                    )
                else:
                    spaces["pixels"] = gym.spaces.Box(
                        low=0, high=255, shape=pbox.shape, dtype=np.uint8
                    )
            if want_state:
                self._raw_state_space = raw.spaces["state"]
                dim = _flat_dim(self._raw_state_space)
                spaces["state"] = gym.spaces.Box(
                    low=-20.0, high=20.0, shape=(dim,), dtype=np.float32
                )
            if include_text and has_text:
                spaces["text"] = gym.spaces.Box(
                    low=0.0, high=1.0, shape=(text_buckets,), dtype=np.float32
                )
        else:
            self._raw_state_space = raw
            dim = max(1, _flat_dim(raw))
            spaces["state"] = gym.spaces.Box(
                low=-20.0, high=20.0, shape=(dim,), dtype=np.float32
            )

        self.observation_space = gym.spaces.Dict(spaces)

    def observation(self, observation: Any) -> dict[str, np.ndarray]:
        self._last_raw_obs = observation
        out: dict[str, np.ndarray] = {}
        if "pixels" in self.observation_space.spaces:
            pix = np.asarray(observation["pixels"], dtype=np.uint8)
            if self._channels_first and pix.ndim == 3:
                pix = np.transpose(pix, (2, 0, 1))
            out["pixels"] = np.ascontiguousarray(pix)
        if "state" in self.observation_space.spaces and self._raw_state_space is not None:
            raw_val = observation["state"] if self._is_dict else observation
            vec = _flatten_value(self._raw_state_space, raw_val)
            if self.symlog_state:
                vec = symlog(vec)
            out["state"] = np.clip(vec, -20.0, 20.0).astype(np.float32, copy=False)
        if "text" in self.observation_space.spaces:
            txt = str(observation.get("text", "")) if isinstance(observation, Mapping) else ""
            out["text"] = hash_text_bow(txt, self.text_buckets)
        return out


class VidyaActionAdapter(gym.ActionWrapper):
    """Flattens Dict-of-Discrete actions (filtering to `active_controls`) into MultiDiscrete."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        space = env.action_space
        self._mode: str = "passthrough"
        self._active_keys: tuple[str, ...] = ()
        self._defaults: dict[str, int] = {}

        if isinstance(space, gym.spaces.Dict):
            if not all(isinstance(sub, gym.spaces.Discrete) for sub in space.spaces.values()):
                bad = {
                    k: type(v).__name__
                    for k, v in space.spaces.items()
                    if not isinstance(v, gym.spaces.Discrete)
                }
                raise ValueError(
                    f"VidyaActionAdapter expects Dict of Discrete actions; got {bad}"
                )
            active_raw = getattr(env, "active_controls", None)
            if not active_raw:
                active_raw = getattr(env.unwrapped, "active_controls", None)
            active_set = set(active_raw) if active_raw else None

            noop_raw = getattr(env, "noop_action", None)
            if not isinstance(noop_raw, Mapping):
                noop_raw = getattr(env.unwrapped, "noop_action", None)
            noop_map = noop_raw if isinstance(noop_raw, Mapping) else {}

            active_keys: list[str] = []
            for key in space.spaces:
                default_val = noop_map.get(key, 0)
                self._defaults[key] = int(np.asarray(default_val).item())
                if active_set is None or key in active_set:
                    active_keys.append(key)
            if not active_keys:
                active_keys = list(space.spaces)
            self._active_keys = tuple(active_keys)
            nvec = [int(space.spaces[k].n) for k in self._active_keys]  # type: ignore[union-attr]
            if len(nvec) == 1:
                self._mode = "dict_single"
                self.action_space = gym.spaces.Discrete(nvec[0])
            else:
                self._mode = "dict_multi"
                self.action_space = gym.spaces.MultiDiscrete(nvec)
        else:
            self.action_space = space

    @property
    def active_keys(self) -> tuple[str, ...]:
        return self._active_keys

    def action(self, action: Any) -> Any:
        if self._mode == "passthrough":
            return action
        out = dict(self._defaults)
        if self._mode == "dict_single":
            out[self._active_keys[0]] = int(np.asarray(action).item())
            return out
        arr = np.asarray(action).reshape(-1)
        for idx, key in enumerate(self._active_keys):
            out[key] = int(arr[idx])
        return out

    def _find_action_map(self) -> Any | None:
        cur: Any = self.env
        while cur is not None:
            amap = getattr(cur, "action_map", None)
            if amap is not None and hasattr(amap, "encode"):
                return amap
            cur = getattr(cur, "env", None)
        return None

    def encode_action(self, raw_action: Any) -> Any:
        """Inverse of `action()`: convert a raw VidyaGym Dict (or scalar/array) into SB3 space."""
        if self._mode == "passthrough":
            return raw_action
        if isinstance(raw_action, Mapping):
            # If the underlying env wraps continuous Box controls (e.g. yaw/pitch) via
            # DiscreteActions, quantize continuous floats or out-of-bin values into bin indices.
            amap = self._find_action_map()
            if amap is not None:
                tables = getattr(amap, "tables", None) or {}
                needs_encode = False
                for k in self._active_keys:
                    if k not in tables or k not in raw_action:
                        continue
                    v = raw_action[k]
                    if isinstance(v, (float, np.floating)):
                        needs_encode = True
                        break
                    if isinstance(v, (int, np.integer)) and not (0 <= int(v) < len(tables[k])):
                        needs_encode = True
                        break
                if needs_encode:
                    try:
                        raw_action = amap.encode(raw_action)
                    except Exception:
                        pass
            if self._mode == "dict_single":
                k = self._active_keys[0]
                return int(np.asarray(raw_action.get(k, self._defaults[k])).item())
            return np.asarray(
                [int(np.asarray(raw_action.get(k, self._defaults[k])).item()) for k in self._active_keys],
                dtype=np.int64,
            )
        if self._mode == "dict_single":
            return int(np.asarray(raw_action).item())
        return np.asarray(raw_action, dtype=np.int64).reshape(-1)


class VidyaActionMasker(gym.Wrapper):
    """Exposes `action_masks()` for `sb3_contrib.MaskablePPO` from `legal_actions` / `action_mask`."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._last_info: dict[str, Any] = {}
        self._has_masking = self._detect_masking()

    def _detect_masking(self) -> bool:
        if getattr(self.env, "legal_actions", None) is not None:
            return True
        task = getattr(self.env.unwrapped, "task", None)
        if task is not None and callable(getattr(task, "legal_actions", None)):
            return True
        if task is not None and callable(getattr(task, "action_mask", None)):
            return True
        return False

    @property
    def has_masking(self) -> bool:
        return self._has_masking or ("legal_actions" in self._last_info) or (
            "action_mask" in self._last_info
        )

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self._last_info = dict(info) if isinstance(info, Mapping) else {}
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_info = dict(info) if isinstance(info, Mapping) else {}
        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        space = self.action_space
        if isinstance(space, gym.spaces.Discrete):
            n = int(space.n)
            legal = self._last_info.get("legal_actions") or getattr(self.env, "legal_actions", None)
            if isinstance(legal, Mapping) and legal:
                mask = np.zeros((n,), dtype=bool)
                for val in legal.values():
                    act = val[0] if isinstance(val, tuple) else val
                    if isinstance(act, Mapping):
                        idx = int(next(iter(act.values())))
                    else:
                        idx = int(np.asarray(act).item())
                    if 0 <= idx < n:
                        mask[idx] = True
                if mask.any():
                    return mask
            raw_mask = self._last_info.get("action_mask") or getattr(self.env, "action_mask", None)
            if isinstance(raw_mask, np.ndarray) and raw_mask.size == n:
                return raw_mask.astype(bool)
            return np.ones((n,), dtype=bool)

        if isinstance(space, gym.spaces.MultiDiscrete):
            total = int(np.sum(space.nvec))
            raw_mask = self._last_info.get("action_mask") or getattr(self.env, "action_mask", None)
            active_keys = getattr(self.env, "active_keys", ())
            if isinstance(raw_mask, Mapping) and active_keys:
                parts: list[np.ndarray] = []
                for key, n in zip(active_keys, space.nvec):
                    arr = raw_mask.get(key)
                    if arr is not None and len(arr) == int(n):
                        parts.append(np.asarray(arr, dtype=bool))
                    else:
                        parts.append(np.ones((int(n),), dtype=bool))
                return np.concatenate(parts)
            return np.ones((total,), dtype=bool)

        return np.ones((1,), dtype=bool)


def wrap_for_sb3(
    env: gym.Env,
    *,
    obs_mode: str = "auto",
    include_text: bool = False,
    text_buckets: int = 256,
    symlog_state: bool = True,
) -> VidyaActionMasker:
    """Apply standard Obs -> Action -> Masker wrappers to any VidyaGym env."""
    wrapped: gym.Env = VidyaObsAdapter(
        env,
        obs_mode=obs_mode,
        include_text=include_text,
        text_buckets=text_buckets,
        symlog_state=symlog_state,
    )
    wrapped = VidyaActionAdapter(wrapped)
    return VidyaActionMasker(wrapped)


__all__ = [
    "VidyaActionAdapter",
    "VidyaActionMasker",
    "VidyaObsAdapter",
    "hash_text_bow",
    "symlog",
    "wrap_for_sb3",
]
