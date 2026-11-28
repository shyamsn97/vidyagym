"""Host/game platform and launch-method schema values."""

from enum import StrEnum
from typing import Literal


class Platform(StrEnum):
    ANY = "any"
    WINDOWS = "windows"
    MACOS = "macos"
    LINUX = "linux"


LaunchVia = Literal[
    "auto",
    "native",
    "native-steam",
    "steam",
    "proton",
    "proton-steam",
]


__all__ = ["LaunchVia", "Platform"]
