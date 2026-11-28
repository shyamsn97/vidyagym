"""How to start a game binary on this host: native or Proton."""

from __future__ import annotations

import os
import platform as _platform
import shutil
from pathlib import Path
from typing import Protocol

from vidyagym.schemas import Platform


class UnsupportedPlatform(RuntimeError):
    pass


def host_os() -> Platform:
    system = _platform.system()
    if system == "Darwin":
        return Platform.MACOS
    if system == "Windows":
        return Platform.WINDOWS
    return Platform.LINUX


WINDOWS_STEAM_DIR = r"C:\Program Files (x86)\Steam"
WINDOWS_STEAM_EXE = WINDOWS_STEAM_DIR + r"\steam.exe"


class Launcher(Protocol):
    name: str
    steam_exe: str
    """What `{steam}` in a launch command becomes."""

    def available(self) -> tuple[bool, str]:
        """Whether this launcher works on this host, and a human-readable reason."""
        ...

    def wrap(self, command: list[str]) -> list[str]:
        """Turn the manifest launch command into the host command."""
        ...

    def environment(self, adapter_id: str) -> dict[str, str]:
        """Extra environment variables for the game process."""
        ...


class NativeLauncher:
    name = "native"

    @property
    def steam_exe(self) -> str:
        return {
            Platform.MACOS: "/Applications/Steam.app/Contents/MacOS/steam_osx",
            Platform.WINDOWS: WINDOWS_STEAM_EXE,
        }.get(host_os(), "steam")

    def available(self) -> tuple[bool, str]:
        return True, "runs the command directly"

    def wrap(self, command: list[str]) -> list[str]:
        return list(command)

    def environment(self, adapter_id: str) -> dict[str, str]:
        return {}


class ProtonLauncher:
    """Runs Windows binaries through Proton via umu-launcher on Linux."""

    name = "proton"
    steam_exe = WINDOWS_STEAM_EXE

    def __init__(self, umu: str | None = None, prefixes: str | Path | None = None):
        self.umu = umu or os.environ.get("VIDYAGYM_UMU_RUN", "umu-run")
        self.prefixes = Path(
            prefixes
            or os.environ.get("VIDYAGYM_PROTON_PREFIXES", "~/.vidyagym/prefixes")
        ).expanduser()

    def available(self) -> tuple[bool, str]:
        if shutil.which(self.umu) is None:
            return False, "umu-run not found; install umu-launcher"
        return True, "umu-launcher"

    def wrap(self, command: list[str]) -> list[str]:
        return [self.umu, *command]

    def environment(self, adapter_id: str) -> dict[str, str]:
        env = {
            "WINEPREFIX": str(self.prefixes / adapter_id),
            "GAMEID": os.environ.get("VIDYAGYM_UMU_GAMEID", "0"),
        }
        if "PROTONPATH" in os.environ:
            env["PROTONPATH"] = os.environ["PROTONPATH"]
        return env


LAUNCHERS = {
    "native": NativeLauncher,
    "proton": ProtonLauncher,
}

MATRIX: dict[tuple[Platform, Platform], str] = {
    (Platform.ANY, Platform.MACOS): "native",
    (Platform.ANY, Platform.LINUX): "native",
    (Platform.ANY, Platform.WINDOWS): "native",
    (Platform.MACOS, Platform.MACOS): "native",
    (Platform.LINUX, Platform.LINUX): "native",
    (Platform.WINDOWS, Platform.WINDOWS): "native",
    (Platform.WINDOWS, Platform.LINUX): "proton",
}


def select_launcher(
    game_platform: Platform | str,
    host: Platform | str | None = None,
) -> Launcher:
    """Pick the launcher fixed by the game platform and host OS."""

    game_platform = Platform(game_platform)
    host = Platform(host) if host else host_os()
    try:
        return LAUNCHERS[MATRIX[(game_platform, host)]]()
    except KeyError:
        raise UnsupportedPlatform(
            f"a {game_platform.value} game cannot run on a {host.value} host"
        ) from None
