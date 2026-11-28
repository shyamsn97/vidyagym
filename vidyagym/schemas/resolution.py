"""Shared resolution parsing at the dependency floor."""

from __future__ import annotations

import re
from collections.abc import Sequence

RESOLUTION = r"^[1-9][0-9]*x[1-9][0-9]*$"
Resolution = tuple[int, int]


def parse_resolution(value: str | Sequence[int]) -> Resolution:
    """Parse ``WIDTHxHEIGHT`` or a two-item sequence as positive integers."""

    if isinstance(value, str):
        if not re.match(RESOLUTION, value.strip()):
            raise ValueError(f"resolution must look like 1280x720, got {value!r}")
        width, height = value.strip().split("x")
        return int(width), int(height)
    width, height = (int(item) for item in value)
    if width < 1 or height < 1:
        raise ValueError(f"resolution must be positive, got {value!r}")
    return width, height


__all__ = ["RESOLUTION", "Resolution", "parse_resolution"]
