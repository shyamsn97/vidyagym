"""Categorical actions: every continuous action becomes a `Discrete` choice of values.

A plugin declares the bridge's real action space, with a scalar `Box` per continuous axis (yaw and
pitch in degrees per step, say). Unless `discretize` is off, `make()` exposes each such `Box` as a
`Discrete` of `bins` values between its bounds, and sends the chosen value to the bridge. Every
setting is configurable, with the same precedence as timing: the defaults, then the package's
`actions:` in `vidyagym.yaml`, then `make(actions=...)`:

    actions:
      discretize: true    # false: keep the continuous spaces
      bins: 11            # values per axis (VPT used 11 per camera axis)
      spacing: mu_law     # mu_law (fine near 0, coarse at the ends) or uniform
      mu: 5.0
      axes:               # per-axis overrides, by action key
        yaw: {bins: 15}
        pitch: {bins: 7, low: -5, high: 5}
        zoom: {values: [-1, 0, 1]}

Whenever 0 lies within an axis's range, one of its values is exactly 0 (no turn).
`DiscreteActions` applies the same mapping to any Gymnasium environment with a `Dict` action space.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import gymnasium as gym
import numpy as np

Spacing = Literal["mu_law", "uniform"]


class ActionConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Axis:
    """How one continuous action is discretized; unset fields use the config's defaults."""

    bins: int | None = None
    spacing: Spacing | None = None
    mu: float | None = None
    low: float | None = None
    high: float | None = None
    values: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ActionConfig:
    discretize: bool = True
    bins: int = 11
    spacing: Spacing = "mu_law"
    mu: float = 5.0
    axes: dict[str, Axis] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, axis in {"": Axis(self.bins, self.spacing, self.mu), **self.axes}.items():
            where = f"actions.axes.{name}" if name else "actions"
            if axis.bins is not None and axis.bins < 2:
                raise ActionConfigError(f"{where}.bins must be at least 2")
            if axis.spacing is not None and axis.spacing not in ("mu_law", "uniform"):
                raise ActionConfigError(f"{where}.spacing must be mu_law or uniform")
            if axis.mu is not None and axis.mu <= 0:
                raise ActionConfigError(f"{where}.mu must be positive")
            if axis.values is not None and len(axis.values) < 2:
                raise ActionConfigError(f"{where}.values needs at least 2 values")
            if axis.low is not None and axis.high is not None and axis.low >= axis.high:
                raise ActionConfigError(f"{where}.low must be below high")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ActionConfig:
        return cls().replace(data or {})

    def replace(self, data: dict[str, Any]) -> ActionConfig:
        """This config with `data`'s fields; `axes` entries merge per axis and per field."""

        known = {f.name for f in fields(self)}
        unknown = set(data) - known
        if unknown:
            raise ActionConfigError(f"unknown actions fields: {sorted(unknown)}")
        top = {k: v for k, v in data.items() if k != "axes"}
        axes = dict(self.axes)
        for name, raw in (data.get("axes") or {}).items():
            raw = dict(raw or {})
            bad = set(raw) - {f.name for f in fields(Axis)}
            if bad:
                raise ActionConfigError(f"unknown actions.axes.{name} fields: {sorted(bad)}")
            if raw.get("values") is not None:
                raw["values"] = tuple(float(v) for v in raw["values"])
            axes[name] = replace(axes.get(name, Axis()), **raw)
        return replace(self, **top, axes=axes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "discretize": self.discretize,
            "bins": self.bins,
            "spacing": self.spacing,
            "mu": self.mu,
            "axes": {
                name: {k: v for k, v in vars(axis).items() if v is not None}
                for name, axis in self.axes.items()
            },
        }

    def table(self, key: str, box: gym.spaces.Box) -> np.ndarray:
        """The values `key`'s bins send, in increasing order."""

        axis = self.axes.get(key, Axis())
        if axis.values is not None:
            return np.asarray(sorted(axis.values), dtype=np.float64)
        low = float(np.asarray(box.low).reshape(-1)[0]) if axis.low is None else axis.low
        high = float(np.asarray(box.high).reshape(-1)[0]) if axis.high is None else axis.high
        if not (np.isfinite(low) and np.isfinite(high)):
            raise ActionConfigError(
                f"action {key!r} is an unbounded Box; give it bounds or set "
                f"actions.axes.{key}.low/high or values"
            )
        bins = axis.bins or self.bins
        x = np.linspace(-1.0, 1.0, bins)
        if (axis.spacing or self.spacing) == "mu_law":
            mu = axis.mu or self.mu
            x = np.sign(x) * np.expm1(np.abs(x) * np.log1p(mu)) / mu
        values = (low + high) / 2 + x * (high - low) / 2
        if low < 0 < high:
            values[np.argmin(np.abs(values))] = 0.0
        return values


def resolve_actions(
    declared: dict[str, Any] | None, requested: ActionConfig | dict[str, Any] | bool | None
) -> ActionConfig:
    """The defaults, then the package's `actions:`, then `make(actions=...)` (an `ActionConfig`
    replaces everything, a dict overrides fields, `False` turns discretizing off)."""

    config = ActionConfig.from_dict(declared)
    if isinstance(requested, ActionConfig):
        return requested
    if isinstance(requested, bool):
        return replace(config, discretize=requested)
    if requested:
        return config.replace(requested)
    return config


class ActionMap:
    """Between the action space a policy sees (`space`) and the bridge's (`inner`)."""

    def __init__(self, inner: gym.Space, config: ActionConfig | None = None):
        config = config or ActionConfig()
        self.inner = inner
        self.config = config
        self.tables: dict[str, np.ndarray] = {}
        if config.discretize and isinstance(inner, gym.spaces.Dict):
            for key, sub in inner.spaces.items():
                if isinstance(sub, gym.spaces.Box):
                    if sub.shape not in ((), (1,)):
                        raise ActionConfigError(
                            f"action {key!r} is a {sub.shape} Box; declare one scalar Box per "
                            "axis (e.g. yaw and pitch) so each can be discretized"
                        )
                    self.tables[key] = config.table(key, sub)
        elif config.discretize and isinstance(inner, gym.spaces.Box):
            raise ActionConfigError(
                "the action space is a bare Box; declare a Dict with one scalar Box per axis"
            )
        if self.tables:
            assert isinstance(inner, gym.spaces.Dict)
            self.space: gym.Space = gym.spaces.Dict(
                {
                    key: gym.spaces.Discrete(len(self.tables[key])) if key in self.tables else sub
                    for key, sub in inner.spaces.items()
                }
            )
        else:
            self.space = inner

    @property
    def active(self) -> bool:
        return bool(self.tables)

    def decode(self, action: Any) -> Any:
        """The bridge's action for a policy's action (bin numbers become their values)."""

        if not self.tables:
            return action
        assert isinstance(self.inner, gym.spaces.Dict)
        decoded = dict(action)
        for key, table in self.tables.items():
            raw = action[key]
            if isinstance(raw, (bool, float, np.floating, np.bool_)) or (
                isinstance(raw, np.ndarray) and not np.issubdtype(raw.dtype, np.integer)
            ):
                raise TypeError(
                    f"discretized action {key!r} expects an integer bin index in "
                    f"[0, {len(table) - 1}], got {type(raw).__name__} ({raw!r}); "
                    "pass a bin index, call env.encode(...), or use make(..., actions=False)"
                )
            idx = int(raw.item() if isinstance(raw, np.ndarray) else raw)
            if not (0 <= idx < len(table)):
                raise ValueError(
                    f"discretized action {key!r} bin index {idx} out of range "
                    f"[0, {len(table) - 1}]"
                )
            box = self.inner[key]
            decoded[key] = np.asarray(table[idx], dtype=box.dtype).reshape(box.shape)
        return decoded

    def encode(self, action: Any) -> Any:
        """The policy's action nearest a bridge action (each value becomes its nearest bin)."""

        if not self.tables or action is None:
            return action
        encoded = dict(action)
        for key, table in self.tables.items():
            value = float(np.asarray(action[key]).reshape(-1)[0])
            encoded[key] = np.int64(np.argmin(np.abs(table - value)))
        return encoded

    def bin_labels(self, key: str) -> dict[str, str]:
        """Human-readable label for each discrete bin of `key`, matching the exact bin value."""

        table = self.tables[key]
        lower = key.lower()
        labels: dict[str, str] = {}
        for idx, raw in enumerate(table):
            val = float(raw)
            if abs(val) < 1e-9:
                labels[str(idx)] = "no turn" if "yaw" in lower else "no change"
            elif "yaw" in lower:
                direction = "left" if val < 0 else "right"
                labels[str(idx)] = f"turn {abs(val):.3g} degrees {direction}"
            elif "pitch" in lower:
                direction = "up" if val < 0 else "down"
                labels[str(idx)] = f"look {abs(val):.3g} degrees {direction}"
            else:
                labels[str(idx)] = f"{val:+.3g}"
        return labels

    def describe(self) -> dict[str, Any]:
        """The resolved config and each axis's values, for trace headers."""

        return {
            **self.config.to_dict(),
            "tables": {key: [float(v) for v in table] for key, table in self.tables.items()},
        }


class DiscreteActions(gym.ActionWrapper):
    """Each scalar `Box` in a `Dict` action space becomes a `Discrete` choice of values.

    `make()` already does this for VidyaGym environments; use the wrapper for other Gymnasium
    environments."""

    def __init__(self, env: gym.Env, config: ActionConfig | dict[str, Any] | None = None):
        super().__init__(env)
        if not isinstance(config, ActionConfig):
            config = ActionConfig.from_dict(config)
        self.map = ActionMap(env.action_space, config)
        self.action_space = self.map.space
        self._legal_actions: dict[str, tuple[Any, str]] | None = None
        self._action_mask: dict[str, np.ndarray] | None = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env, name)

    @property
    def action_map(self) -> ActionMap:
        return self.map

    @property
    def noop_action(self) -> Any:
        return self.map.encode(getattr(self.env, "noop_action", None))

    @property
    def legal_actions(self) -> dict[str, tuple[Any, str]] | None:
        return self._legal_actions

    @property
    def action_mask(self) -> dict[str, np.ndarray] | None:
        return self._action_mask

    def sample_action(self) -> Any:
        if self._legal_actions:
            keys = sorted(self._legal_actions)
            idx = int(self.action_space.np_random.integers(len(keys)))
            return self._legal_actions[keys[idx]][0]
        if self._action_mask is not None:
            from vidyagym.gym.input_space import sample_masked_action

            return sample_masked_action(
                self.action_space,
                action_mask=self._action_mask,
                noop=self.noop_action,
            )
        active = tuple(getattr(self.env, "active_controls", ()) or ())
        if active and isinstance(self.action_space, gym.spaces.Dict):
            from vidyagym.gym.input_space import build_action_mask, sample_masked_action

            mask = build_action_mask(
                self.action_space, noop=self.noop_action, active_controls=active
            )
            return sample_masked_action(
                self.action_space, action_mask=mask, noop=self.noop_action
            )
        return self.action_space.sample()

    def _encode_info(self, info: dict[str, Any]) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        legal = info.get("legal_actions")
        if legal is None:
            self._legal_actions = None
        else:
            encoded = {
                move: (self.map.encode(action), text) for move, (action, text) in legal.items()
            }
            self._legal_actions = encoded
            updates["legal_actions"] = encoded

        raw_mask = info.get("action_mask")
        if raw_mask is None:
            active = tuple(getattr(self.env, "active_controls", ()) or ())
            if active and isinstance(self.action_space, gym.spaces.Dict):
                from vidyagym.gym.input_space import build_action_mask

                adapted = build_action_mask(
                    self.action_space, noop=self.noop_action, active_controls=active
                )
            else:
                adapted = None
            self._action_mask = adapted
            if adapted is not None:
                updates["action_mask"] = adapted
        else:
            from vidyagym.gym.input_space import adapt_action_mask

            adapted = adapt_action_mask(
                self.action_space, raw_mask, noop=self.noop_action
            )
            self._action_mask = adapted
            if adapted is not None:
                updates["action_mask"] = adapted
        return {**info, **updates} if updates else info

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        return observation, self._encode_info(info)

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(self.action(action))
        return observation, reward, terminated, truncated, self._encode_info(info)

    def action(self, action: Any) -> Any:
        return self.map.decode(action)

    def encode(self, action: Any) -> Any:
        return self.map.encode(action)


__all__ = [
    "ActionConfig",
    "ActionConfigError",
    "ActionMap",
    "Axis",
    "DiscreteActions",
    "resolve_actions",
]
