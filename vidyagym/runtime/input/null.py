"""In-memory no-op input driver for unit tests and headless dry runs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from vidyagym.gym.input_space import InputConfig
from vidyagym.runtime.input.protocol import InputStateTracker


@dataclass
class RecordedInput:
    pressed: list[str]
    released: list[str]
    dx: int
    dy: int
    focused: bool


class NullInputDriver:
    """Records transitions and mouse deltas in memory without touching OS input."""

    def __init__(self) -> None:
        self._tracker = InputStateTracker()
        self.events: list[RecordedInput] = []
        self.focus_calls: int = 0
        self.release_calls: int = 0

    def focus(self, *, pids: Iterable[int]) -> None:
        self.focus_calls += 1

    def apply(
        self,
        action: dict[str, Any],
        *,
        pids: Iterable[int],
        config: InputConfig,
        focus: bool = False,
    ) -> None:
        if focus:
            self.focus(pids=pids)
        pressed, released = self._tracker.diff_keys(
            action, active_controls=config.active_controls or None
        )
        dx, dy = self._tracker.compute_mouse_delta(action, config)
        self.events.append(RecordedInput(pressed, released, dx, dy, focus))

    def release_all(self) -> None:
        self.release_calls += 1
        released = self._tracker.clear_held()
        if released:
            self.events.append(RecordedInput([], released, 0, 0, False))


__all__ = ["NullInputDriver", "RecordedInput"]
