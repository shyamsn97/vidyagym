"""Bound game operations supplied to bridge runtime objects."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .specs import CaptureOptions, LaunchOptions


@runtime_checkable
class GameOperations(Protocol):
    """Launch and capture one approved environment package."""

    def launch(self, options: LaunchOptions) -> Any: ...

    def capture(self, options: CaptureOptions) -> Any: ...


__all__ = ["GameOperations"]
