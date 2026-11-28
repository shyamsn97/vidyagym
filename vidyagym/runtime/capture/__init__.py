"""Pixels from a game's window."""

from .core import (
    CaptureError,
    Frame,
    WindowCapture,
    crop_to_aspect,
    descendants,
    game_window,
    resize,
    windows,
)

__all__ = [
    "CaptureError",
    "Frame",
    "WindowCapture",
    "crop_to_aspect",
    "descendants",
    "game_window",
    "resize",
    "windows",
]
