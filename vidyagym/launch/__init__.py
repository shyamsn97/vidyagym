"""Launch games on this host: native, CrossOver (macOS), or Proton (Linux)."""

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
from .process import (
    GameHandle,
    HostClient,
    LaunchError,
    expand_command,
    start_game,
    start_local,
)

__all__ = [
    "LAUNCHERS",
    "CrossOverLauncher",
    "GameHandle",
    "HostClient",
    "LaunchError",
    "Launcher",
    "NativeLauncher",
    "ProtonLauncher",
    "UnsupportedPlatform",
    "expand_command",
    "host_os",
    "select_launcher",
    "start_game",
    "start_local",
]
