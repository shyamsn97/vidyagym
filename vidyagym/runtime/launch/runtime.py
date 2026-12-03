"""Prepare the host to run a package's game: runtime checks and native Steam setup."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vidyagym.checks import CheckSuite, Fail, Skip, check
from vidyagym.runtime.launch.launchers import host_os, select_launcher
from vidyagym.paths import logs_dir
from vidyagym.runtime.specs import LaunchSpec
from vidyagym.schemas import Platform, Report

class SetupError(RuntimeError):
    pass


class RuntimeChecks(CheckSuite):
    """What this host still needs to run a package's game."""

    def __init__(self, spec: LaunchSpec | None = None):
        if spec is not None and not isinstance(spec, LaunchSpec) and hasattr(spec, "launch_spec"):
            spec = spec.launch_spec()
        self.spec = spec
        self.launcher = select_launcher(spec.platform) if spec else None

    @check("runtime", name="launcher")
    def launcher_available(self) -> str:
        if self.launcher is None:
            raise Skip("no package selected")
        ok, reason = self.launcher.available()
        if not ok:
            raise Fail(f"{self.launcher.name}: {reason}")
        return f"{self.launcher.name}: {reason}"

    @check("runtime", fix="vidyagym runtime setup")
    def steam(self) -> str:
        if self.spec is None or self.spec.steam_app is None:
            raise Skip("the game is not a Steam game")
        executable = native_steam_exe()
        if executable is None:
            raise Fail("Steam is not installed on this machine")
        return f"Steam at {executable}"

    @check("runtime")
    def app(self) -> str:
        if self.spec is None or self.spec.steam_app is None:
            raise Skip("no steam_app in the manifest")
        app_id = self.spec.steam_app
        app = next((game for game in steam_games() if game.get("appid") == str(app_id)), None)
        if app is None:
            raise Fail(f"Steam app {app_id} is not installed; install it in Steam")
        return f"Steam app {app_id}: {app['name']} at {app['path']}"


def check(spec: LaunchSpec | None = None) -> Report:
    """What this host still needs to run the package's game (or Windows Steam games)."""

    return RuntimeChecks(spec).run()


def setup(
    spec: LaunchSpec | None = None,
    log: Callable[[str], None] = print,
) -> Report:
    """Start native Steam when the selected package needs it, then return readiness."""

    if spec is not None and spec.steam_app is not None:
        try:
            ensure_native_steam()
        except SetupError as exc:
            log(f"ACTION NEEDED: {exc}")
    return check(spec)


MAC_STEAM_APPS = [Path("/Applications/Steam.app"), Path("~/Applications/Steam.app")]


def native_steam_exe() -> str | None:
    """This machine's Steam client, if installed."""

    system = host_os()
    if system is Platform.MACOS:
        for app in MAC_STEAM_APPS:
            exe = app.expanduser() / "Contents/MacOS/steam_osx"
            if exe.is_file():
                return str(exe)
        return None
    if system is Platform.WINDOWS:
        from vidyagym.runtime.launch.launchers import WINDOWS_STEAM_EXE

        return WINDOWS_STEAM_EXE if Path(WINDOWS_STEAM_EXE).is_file() else None
    return shutil.which("steam")


def native_steam_running() -> bool:
    if host_os() is Platform.WINDOWS:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq steam.exe"], capture_output=True, text=True
        ).stdout
        return "steam.exe" in out.lower()
    out = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        exe = line.split(" -", 1)[0].strip()
        if exe.endswith("/steam_osx") or exe.endswith("/steam") or exe.endswith("steam.sh"):
            return True
    return False


def ensure_native_steam(wait: float = 60) -> None:
    """Start this machine's Steam client in the background unless it is already running."""

    if native_steam_running():
        return
    exe = native_steam_exe()
    if exe is None:
        raise SetupError("Steam is not installed on this machine")
    import os

    if host_os() is Platform.MACOS:
        command = ["open", "-g", "-a", str(Path(exe).parents[2])]
    elif os.environ.get("VIDYAGYM_STEAM_OFFLINE") == "1":
        command = [exe, "-silent", "-offline", "-no-browser", "-nofriendsui", "-nochatui"]
    else:
        command = [exe, "-silent"]
    with (logs_dir() / "steam-native.log").open("ab") as out:
        subprocess.Popen(
            command,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    deadline = time.monotonic() + wait
    while not native_steam_running() and time.monotonic() < deadline:
        time.sleep(1)
    if not native_steam_running():
        raise SetupError(f"Steam did not start within {wait:g}s")


def steam_games() -> list[dict[str, Any]]:
    """Installed Steam games discovered by the vendored cross-platform scanner."""

    scan = importlib.import_module("vidyagym.vendor.universal_modder.um.scan")
    return [g for g in scan.steam_games() if g.get("store") == "steam"]


def find_steam_game_dir(steam_app: int | None) -> Path | None:
    """Locate an installed Steam game's directory on this machine from its app id."""

    if steam_app is None:
        return None
    app_id = str(steam_app)
    for game in steam_games():
        if str(game.get("appid") or "") == app_id and game.get("path"):
            path = Path(game["path"]).expanduser()
            if path.is_dir():
                return path
    return None
