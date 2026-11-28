"""Pixel-frame normalization and digest helpers."""

from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np

Region = tuple[int, int, int, int]


def frame_digest(
    frame: np.ndarray,
    *,
    region: Region | None = None,
    encoding: Literal["hex", "bytes"] = "hex",
    length: int | None = None,
) -> str | bytes:
    """Hash a contiguous frame, optionally restricted to ``top,bottom,left,right``."""

    pixels = frame
    if region is not None:
        top, bottom, left, right = region
        pixels = pixels[top:bottom, left:right]
    digest = hashlib.sha1(np.ascontiguousarray(pixels).tobytes()).digest()
    if encoding == "bytes":
        return digest[:length] if length is not None else digest
    encoded = digest.hex()
    return encoded[:length] if length is not None else encoded


__all__ = ["Region", "frame_digest"]
