"""Launch games on this host: native, CrossOver (macOS), or Proton (Linux)."""

from .game import (
    Game,
    GameHandle,
    LaunchError,
    LocalGame,
    expand_command,
    stop_leftovers,
)
from .launchers import (
    LAUNCHERS,
    CrossOverLauncher,
    Launcher,
    NativeLauncher,
    ProtonLauncher,
    UnsupportedPlatform,
    host_os,
    select_launcher,
)

__all__ = [
    "LAUNCHERS",
    "CrossOverLauncher",
    "Game",
    "GameHandle",
    "LaunchError",
    "Launcher",
    "LocalGame",
    "NativeLauncher",
    "ProtonLauncher",
    "UnsupportedPlatform",
    "expand_command",
    "host_os",
    "select_launcher",
    "stop_leftovers",
]
