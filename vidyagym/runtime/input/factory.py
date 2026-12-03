"""Factory for VidyaGym host-side OS keyboard/mouse input drivers."""

from __future__ import annotations

import os

from vidyagym.runtime.input.null import NullInputDriver
from vidyagym.runtime.input.protocol import InputDriver, InputError


def create_input_driver(backend: str | None = None) -> InputDriver:
    """Create a host OS input driver (`pynput` by default, or `null` for headless tests)."""

    selected = (backend or os.environ.get("VIDYAGYM_INPUT_BACKEND") or "auto").strip().lower()
    if selected == "null":
        return NullInputDriver()
    if selected in ("auto", "pynput"):
        from vidyagym.runtime.input.pynput_driver import PynputInputDriver

        return PynputInputDriver()
    raise InputError(f"unknown host input backend: {selected!r}")


__all__ = ["create_input_driver"]
