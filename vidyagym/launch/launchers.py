"""How to start a game binary on this host: native, CrossOver, or Proton."""

from __future__ import annotations

import os
import platform as _platform
import shutil
from pathlib import Path, PureWindowsPath
from typing import Protocol

from vidyagym.package.manifest import Platform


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


class CrossOverLauncher:
    """Runs Windows binaries inside a CrossOver bottle on macOS."""

    name = "crossover"
    steam_exe = WINDOWS_STEAM_EXE
    steam_dir = WINDOWS_STEAM_DIR

    def __init__(
        self,
        app: str | Path | None = None,
        bottle: str | None = None,
        bottles_dir: str | Path | None = None,
    ):
        self.app = Path(
            app
            or os.environ.get("VIDYAGYM_CROSSOVER_APP", "/Applications/CrossOver.app")
        )
        self.bottle = bottle or os.environ.get("VIDYAGYM_CROSSOVER_BOTTLE", "VidyaGym")
        self.bottles_dir = Path(
            bottles_dir
            or os.environ.get(
                "VIDYAGYM_CROSSOVER_BOTTLES",
                "~/Library/Application Support/CrossOver/Bottles",
            )
        ).expanduser()

    @property
    def wine(self) -> Path:
        return self.app / "Contents/SharedSupport/CrossOver/bin/wine"

    @property
    def wineserver(self) -> Path:
        return self.app / "Contents/SharedSupport/CrossOver/bin/wineserver"

    @property
    def cxbottle(self) -> Path:
        return self.app / "Contents/SharedSupport/CrossOver/bin/cxbottle"

    def available(self) -> tuple[bool, str]:
        if not self.wine.exists():
            return (
                False,
                f"CrossOver not found at {self.app}; `brew install --cask crossover`, "
                "then `vidyagym runtime setup`",
            )
        if not self.bottle_path().is_dir():
            return False, (
                f"CrossOver bottle {self.bottle!r} not found; run `vidyagym runtime setup`"
            )
        return True, f"bottle {self.bottle!r}"

    def windows_path(self, path: str | Path) -> str:
        """A macOS path as the bottle sees it (Z: is the Mac's root)."""

        return "Z:" + str(Path(path).expanduser()).replace("/", "\\")

    def bottle_path(self) -> Path:
        return self.bottles_dir / self.bottle

    def to_host_path(self, windows_path: str) -> Path:
        """`C:\\Games\\X` inside the bottle -> its macOS path."""

        win = PureWindowsPath(windows_path)
        if not win.drive:
            raise ValueError(f"not an absolute Windows path: {windows_path!r}")
        drive = "drive_" + win.drive.rstrip(":").lower()
        return self.bottle_path().joinpath(drive, *win.parts[1:])

    def wrap(self, command: list[str]) -> list[str]:
        return [str(self.wine), "--bottle", self.bottle, *command]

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
    "crossover": CrossOverLauncher,
    "proton": ProtonLauncher,
}

MATRIX: dict[tuple[Platform, Platform], str] = {
    (Platform.ANY, Platform.MACOS): "native",
    (Platform.ANY, Platform.LINUX): "native",
    (Platform.ANY, Platform.WINDOWS): "native",
    (Platform.MACOS, Platform.MACOS): "native",
    (Platform.LINUX, Platform.LINUX): "native",
    (Platform.WINDOWS, Platform.WINDOWS): "native",
    (Platform.WINDOWS, Platform.MACOS): "crossover",
    (Platform.WINDOWS, Platform.LINUX): "proton",
}


def select_launcher(
    game_platform: Platform | str,
    host: Platform | str | None = None,
    override: str | None = None,
) -> Launcher:
    """Pick a launcher from game platform x host OS; `override` or $VIDYAGYM_LAUNCHER wins."""

    override = override or os.environ.get("VIDYAGYM_LAUNCHER")
    if override:
        if override not in LAUNCHERS:
            raise UnsupportedPlatform(
                f"unknown launcher {override!r}; choose from {sorted(LAUNCHERS)}"
            )
        return LAUNCHERS[override]()
    game_platform = Platform(game_platform)
    host = Platform(host) if host else host_os()
    try:
        return LAUNCHERS[MATRIX[(game_platform, host)]]()
    except KeyError:
        raise UnsupportedPlatform(
            f"a {game_platform.value} game cannot run on a {host.value} host"
        ) from None
