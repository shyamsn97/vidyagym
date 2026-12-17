"""Shared protocol and state helpers for host-side OS keyboard/mouse input drivers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from vidyagym.gym.input_space import InputConfig, STANDARD_KEYS


class InputError(RuntimeError):
    """Host OS input injection failed or no compatible input backend is available."""


@dataclass
class InputStateTracker:
    """Tracks held keys/buttons and sub-pixel mouse remainders for one game instance."""

    held: dict[str, int] = field(default_factory=lambda: {k: 0 for k in STANDARD_KEYS})
    rem_x: float = 0.0
    rem_y: float = 0.0
    rem_scroll: float = 0.0

    def is_cursor_mode(self, action: dict[str, Any], config: InputConfig) -> bool:
        """True when this step targets absolute window-normalized `(cursor_x, cursor_y)`."""

        allowed = set(config.active_controls) if config.active_controls else None
        if "cursor_mode" in action and (allowed is None or "cursor_mode" in allowed):
            return bool(int(action["cursor_mode"]))
        return bool(config.cursor_mode)

    def compute_cursor_target(
        self, action: dict[str, Any], config: InputConfig
    ) -> tuple[float, float] | None:
        """Return clamped window-normalized `(x, y)` in `[0, 1] x [0, 1]` if in cursor mode."""

        if not self.is_cursor_mode(action, config):
            return None
        allowed = set(config.active_controls) if config.active_controls else None
        has_x = "cursor_x" in action and (allowed is None or "cursor_x" in allowed)
        has_y = "cursor_y" in action and (allowed is None or "cursor_y" in allowed)
        if not (has_x or has_y):
            return None
        nx = float(action.get("cursor_x", 0.5) if has_x else 0.5)
        ny = float(action.get("cursor_y", 0.5) if has_y else 0.5)
        nx = min(1.0, max(0.0, nx))
        ny = min(1.0, max(0.0, ny))
        return nx, ny

    def compute_scroll(self, action: dict[str, Any], config: InputConfig) -> int:
        """Convert continuous `scroll` wheel delta into integer scroll clicks."""

        allowed = set(config.active_controls) if config.active_controls else None
        raw = (
            float(action.get("scroll", 0.0) or 0.0)
            if (allowed is None or "scroll" in allowed)
            else 0.0
        )
        total = raw + self.rem_scroll
        steps = int(round(total))
        self.rem_scroll = total - steps
        return steps

    def diff_keys(
        self,
        action: dict[str, Any],
        keys: Iterable[str] = STANDARD_KEYS,
        *,
        active_controls: Iterable[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Return `(pressed, released)` key/button names and update held state.

        When `active_controls` is non-empty, any key outside `active_controls` is forced to `0`
        (released if previously held, never pressed) so inactive keys like `esc`/`tab` cannot be
        triggered accidentally.
        """

        allowed = set(active_controls) if active_controls else None
        pressed: list[str] = []
        released: list[str] = []
        for key in keys:
            if allowed is not None and key not in allowed:
                want = 0
            elif key in action:
                want = 1 if bool(action[key]) else 0
            else:
                continue
            cur = self.held.get(key, 0)
            if want and not cur:
                pressed.append(key)
                self.held[key] = 1
            elif not want and cur:
                released.append(key)
                self.held[key] = 0
        return pressed, released

    def compute_mouse_delta(
        self, action: dict[str, Any], config: InputConfig
    ) -> tuple[int, int]:
        """Convert `(yaw, pitch)` degrees into integer relative mouse counts `(dx, dy)`.

        Convention (matches `ActionMap.bin_labels`):
        - positive `yaw` turns right (+dx); negative `yaw` turns left (-dx)
        - positive `pitch` looks down (+dy); negative `pitch` looks up (-dy)
        Set `invert_yaw` / `invert_pitch` in `InputConfig` for games with inverted axes.
        Sub-count remainders accumulate across steps so fine mu-law turns never vanish.
        Returns `(0, 0)` when `cursor_mode` is active for this step.
        """

        if self.is_cursor_mode(action, config):
            return 0, 0
        allowed = set(config.active_controls) if config.active_controls else None
        yaw = (
            float(action.get("yaw", 0.0) or 0.0)
            if (allowed is None or "yaw" in allowed)
            else 0.0
        )
        pitch = (
            float(action.get("pitch", 0.0) or 0.0)
            if (allowed is None or "pitch" in allowed)
            else 0.0
        )
        if config.invert_yaw:
            yaw = -yaw
        if config.invert_pitch:
            pitch = -pitch
        scale = float(config.mouse_counts_per_deg)
        fx = yaw * scale + self.rem_x
        fy = pitch * scale + self.rem_y
        dx = int(round(fx))
        dy = int(round(fy))
        self.rem_x = fx - dx
        self.rem_y = fy - dy
        return dx, dy

    def clear_held(self) -> list[str]:
        """Return every currently held key/button name and reset state to all released."""

        released = [key for key, value in self.held.items() if value]
        for key in released:
            self.held[key] = 0
        self.rem_x = 0.0
        self.rem_y = 0.0
        self.rem_scroll = 0.0
        return released


@runtime_checkable
class InputDriver(Protocol):
    """Platform-specific host OS input injector for one running game instance."""

    def focus(self, *, pids: Iterable[int]) -> None: ...

    def apply(
        self,
        action: dict[str, Any],
        *,
        pids: Iterable[int],
        config: InputConfig,
        focus: bool = False,
    ) -> None: ...

    def release_all(self) -> None: ...


__all__ = ["InputDriver", "InputError", "InputStateTracker"]
