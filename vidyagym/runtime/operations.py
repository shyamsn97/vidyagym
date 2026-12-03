"""Bound game operations supplied to bridge runtime objects."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .specs import CaptureOptions, InputOptions, LaunchOptions, ReleaseInputOptions


@runtime_checkable
class GameOperations(Protocol):
    """Launch, capture, and optionally drive host input for one approved environment package."""

    def launch(self, options: LaunchOptions) -> Any: ...

    def capture(self, options: CaptureOptions) -> Any: ...

    def send_input(self, options: InputOptions) -> Any: ...

    def release_input(self, options: ReleaseInputOptions) -> Any: ...


__all__ = ["GameOperations"]
