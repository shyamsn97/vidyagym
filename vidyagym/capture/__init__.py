"""Pixels from the game's own window, the standard source for `pixels` observations.

Built on xcap (Windows, macOS, Linux X11) through the `vidyagym-capture` extension in
`capture/`. The window is found from the game's processes: the one VidyaGym launched (and its
children) plus anything running from the game directory, so attaching to a running game works.
A covered window is still captured; a minimized one is not. Some engines stop drawing while
their window is fully covered, which capture cannot fix: the frames stop changing.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_SIDE = 64
"""Smaller windows are splash screens, tooltips, and menu-bar items, not the game."""


class CaptureError(RuntimeError):
    """The game window could not be found or captured."""


def _backend():
    try:
        import vidyagym_capture
    except ImportError as exc:
        raise CaptureError(
            "window capture needs the vidyagym-capture extension: "
            "`pip install vidyagym-capture` (or `maturin develop -r` in capture/), "
            "or set `pixels: bridge` in vidyagym.yaml to take frames from the bridge"
        ) from exc
    return vidyagym_capture


def windows() -> list[dict[str, Any]]:
    """Every window xcap sees, front to back: id, pid, app, title, x, y, z, width, height,
    minimized, focused."""

    try:
        return list(_backend().windows())
    except RuntimeError as exc:
        if isinstance(exc, CaptureError):
            raise
        raise CaptureError(f"listing windows failed: {exc}{_permission_hint()}") from exc


def _permission_hint() -> str:
    if sys.platform == "darwin":
        return (
            " (macOS: allow Screen Recording for the app running VidyaGym in System Settings > "
            "Privacy & Security, then restart it)"
        )
    return ""


def descendants(roots: Iterable[int]) -> set[int]:
    """`roots` and every process under them."""

    found = {int(p) for p in roots}
    if not found:
        return found
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    stack = list(found)
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def game_window(pids: Iterable[int]) -> dict[str, Any] | None:
    """The largest visible window owned by `pids` or their children."""

    owners = descendants(pids)
    mine = [
        w
        for w in windows()
        if w["pid"] in owners
        and not w["minimized"]
        and min(w["width"], w["height"]) >= MIN_SIDE
    ]
    return max(mine, key=lambda w: w["width"] * w["height"], default=None)


def crop_to_aspect(image: np.ndarray, aspect: float | None) -> np.ndarray:
    """Drop rows from the top (the title bar) until width / height is `aspect`."""

    if not aspect:
        return image
    height, width = image.shape[:2]
    content = round(width / aspect)
    if 0 < content < height:
        return image[height - content :]
    return image


def resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Area-average down (nearest up) to `height` x `width`."""

    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    if h < height or w < width:
        rows = (np.arange(height) * h // height)[:, None]
        cols = np.arange(width) * w // width
        return image[rows, cols]
    rows = np.arange(height) * h // height
    cols = np.arange(width) * w // width
    summed = np.add.reduceat(np.add.reduceat(image.astype(np.uint32), rows, 0), cols, 1)
    counts = np.diff(np.append(rows, h))[:, None] * np.diff(np.append(cols, w))[None, :]
    return (summed // counts[..., None]).astype(np.uint8)


@dataclass
class Frame:
    pixels: np.ndarray
    """RGB, `(height, width, 3)` uint8."""
    t: float
    """`time.perf_counter()` halfway through the capture."""
    window: dict[str, Any]


class WindowCapture:
    """Captures the game's window, re-finding it when it is recreated (restart, fullscreen
    toggle). `pids` returns the game's current root processes."""

    def __init__(self, pids, aspect: float | None = None):
        self.pids = pids
        self.aspect = aspect
        self.window: dict[str, Any] | None = None

    def find(self) -> dict[str, Any]:
        roots = list(self.pids())
        window = game_window(roots)
        if window is None:
            owned = sorted(descendants(roots))
            raise CaptureError(
                f"no game window found for processes {owned or '(none running)'}; the game "
                "may still be starting, be minimized, or draw no window of its own"
                + _permission_hint()
            )
        self.window = window
        return window

    def grab(self, shape: tuple[int, int] | None = None) -> Frame:
        """The window now, scaled to `shape` = `(height, width)` if given."""

        backend = _backend()
        window = self.window or self.find()
        sent = time.perf_counter()
        try:
            width, height, data = backend.capture(window["id"])
        except LookupError:
            window = self.find()
            sent = time.perf_counter()
            width, height, data = backend.capture(window["id"])
        except RuntimeError as exc:
            raise CaptureError(f"capturing the game window failed: {exc}") from exc
        t = (sent + time.perf_counter()) / 2
        if width == 0 or height == 0:
            raise CaptureError("the game window captured as an empty image" + _permission_hint())
        image = np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3]
        image = crop_to_aspect(image, self.aspect)
        if shape is not None:
            image = resize(image, *shape)
        return Frame(np.ascontiguousarray(image), t, window)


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
