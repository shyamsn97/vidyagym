"""Prepare the host to run a package's game: `vidyagym runtime check` and `runtime setup`.

On macOS, Windows games run in a CrossOver bottle. Setup creates the bottle, installs Windows
Steam into it, links the Mac Steam libraries (so installed games are not downloaded again), and
waits for the one manual step: logging into Steam.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vidyagym.checks import CheckSuite, Fail, Skip, check
from vidyagym.launch.launchers import CrossOverLauncher, host_os, select_launcher
from vidyagym.package.manifest import Manifest, Platform
from vidyagym.paths import home, logs_dir
from vidyagym.schemas import Report

STEAM_SETUP_URL = "https://cdn.akamai.steamstatic.com/client/installer/SteamSetup.exe"
STEAM_FLAGS = ["-cef-disable-gpu", "-cef-disable-sandbox"]
"""Steam's browser (steamwebhelper) stops responding under CrossOver with GPU acceleration."""
BOTTLE_TEMPLATE = "win10_64"
LOGIN_TIMEOUT_S = 600


class SetupError(RuntimeError):
    pass


def _launcher(manifest: Manifest | None):
    if manifest is None:
        return CrossOverLauncher() if host_os() == Platform.MACOS else None
    return select_launcher(manifest.platform)


def _wants_steam(manifest: Manifest | None) -> bool:
    return manifest is None or manifest.steam_app is not None


class RuntimeChecks(CheckSuite):
    """What this host still needs to run the package's game (or Windows Steam games)."""

    def __init__(self, manifest: Manifest | None = None):
        self.manifest = manifest
        self.launcher = _launcher(manifest)

    @property
    def crossover(self) -> CrossOverLauncher:
        if not isinstance(self.launcher, CrossOverLauncher):
            raise Skip("the game does not run through CrossOver")
        return self.launcher

    def _steam(self) -> CrossOverLauncher:
        if not _wants_steam(self.manifest):
            raise Skip("the game is not a Steam game")
        return self.crossover

    @check("runtime", name="launcher")
    def launcher_available(self) -> str:
        if self.launcher is None:
            raise Fail("no Windows runtime for this host")
        ok, reason = self.launcher.available()
        if not ok and not isinstance(self.launcher, CrossOverLauncher):
            raise Fail(f"{self.launcher.name}: {reason}")
        return f"{self.launcher.name}: {reason}"

    @check(
        "runtime",
        name="crossover",
        fix="brew install --cask crossover, then open CrossOver once to start the trial",
    )
    def crossover_installed(self) -> str:
        if not self.crossover.wine.exists():
            raise Fail(f"{self.crossover.app} is not installed")
        return str(self.crossover.app)

    @check("runtime", fix="vidyagym runtime setup")
    def bottle(self) -> str:
        if not self.crossover.bottle_path().is_dir():
            raise Fail(f"no bottle {self.crossover.bottle!r}")
        return f"bottle {self.crossover.bottle!r}"

    @check("runtime", fix="vidyagym runtime setup")
    def steam(self) -> str:
        cx = self._steam()
        if not cx.to_host_path(cx.steam_exe).is_file():
            raise Fail("no Windows Steam in the bottle")
        return "Windows Steam in the bottle"

    @check("runtime", fix="vidyagym runtime setup, then log into Steam in the window it opens")
    def login(self) -> str:
        if not _logged_in(self._steam()):
            raise Fail("no Steam account is signed in")
        return "a Steam account is signed in"

    @check("runtime", fix="vidyagym runtime setup")
    def library(self) -> str:
        cx = self._steam()
        linked = _linked_libraries(cx)
        missing = [root for root in mac_libraries() if cx.windows_path(root) not in linked]
        if missing:
            raise Fail(f"Mac Steam libraries not linked into the bottle: {missing}")
        return "Mac Steam libraries linked into the bottle"

    @check("runtime")
    def app(self) -> str:
        self._steam()
        if self.manifest is None or self.manifest.steam_app is None:
            raise Skip("no steam_app in the manifest")
        app_id = self.manifest.steam_app
        app = _mac_app(app_id)
        if app is None:
            raise Fail(f"Steam app {app_id} is not installed; install it in Steam")
        return f"Steam app {app_id}: {app['name']} at {app['path']}"


def check(manifest: Manifest | None = None) -> Report:
    """What this host still needs to run the package's game (or Windows Steam games)."""

    return RuntimeChecks(manifest).run()


def setup(
    manifest: Manifest | None = None,
    log: Callable[[str], None] = print,
    login_timeout: float = LOGIN_TIMEOUT_S,
) -> Report:
    """Do whatever `check` reports missing, skipping what is already there."""

    launcher = _launcher(manifest)
    if not isinstance(launcher, CrossOverLauncher):
        return check(manifest)
    cx = launcher
    if not cx.wine.exists():
        log(
            "ACTION NEEDED: install CrossOver (brew install --cask crossover) and open it "
            "once to start the trial"
        )
        return check(manifest)
    if not cx.bottle_path().is_dir():
        log(f"creating CrossOver bottle {cx.bottle!r} ({BOTTLE_TEMPLATE})")
        _run(
            [
                str(cx.cxbottle),
                "--bottle",
                cx.bottle,
                "--create",
                "--template",
                BOTTLE_TEMPLATE,
                "--description",
                "VidyaGym",
            ]
        )
    if _wants_steam(manifest):
        if not cx.to_host_path(cx.steam_exe).is_file():
            installer = _download_steam_setup(log)
            log("installing Windows Steam into the bottle")
            _run(cx.wrap([str(installer), "/S"]), timeout=900)
        for root in link_libraries(cx):
            log(f"linked Steam library {root} as {cx.windows_path(root)}")
        if not _logged_in(cx):
            ensure_steam(cx)
            log("ACTION NEEDED: log into Steam in the window that opened")
            deadline = time.monotonic() + login_timeout
            while not _logged_in(cx) and time.monotonic() < deadline:
                time.sleep(2)
            log(
                "Steam login detected"
                if _logged_in(cx)
                else "no Steam login yet; rerun `vidyagym runtime setup` after logging in"
            )
    return check(manifest)


@dataclass
class Session:
    """A bottle's Wine processes: those attached to its live wineserver, and orphans."""

    server: int | None
    live: list[int]
    orphans: list[int]


def server_dir(cx: CrossOverLauncher) -> Path:
    """Wine names the server directory after the prefix's device and inode."""

    st = cx.bottle_path().stat()
    return Path(f"/tmp/.wine-{os.getuid()}/server-{st.st_dev:x}-{st.st_ino:x}")


def _lsof(*args: str) -> list[str]:
    return subprocess.run(["lsof", *args], capture_output=True, text=True).stdout.splitlines()


def _unix_sockets(pids: list[int]) -> dict[int, tuple[set[str], set[str]]]:
    """pid -> (its unix socket addresses, the addresses they are connected to)."""

    found: dict[int, tuple[set[str], set[str]]] = {}
    if not pids:
        return found
    pid = 0
    for line in _lsof("-U", "-a", "-p", ",".join(map(str, pids)), "-F", "pdn"):
        if line.startswith("p"):
            pid = int(line[1:])
            found[pid] = (set(), set())
        elif line.startswith("d") and pid:
            found[pid][0].add(line[1:])
        elif line.startswith("n->0x") and pid:
            found[pid][1].add(line[3:])
    return found


def bottle_session(cx: CrossOverLauncher) -> Session:
    """Every Wine process maps files from the server directory and the wineserver holds its lock,
    so a process whose server connection leads nowhere was stranded by a wineserver that died."""

    root = server_dir(cx) if cx.bottle_path().is_dir() else None
    if root is None or not root.is_dir():
        return Session(None, [], [])
    pids = sorted({int(p) for p in _lsof("-t", "+d", str(root)) if p.strip()})
    server = next((int(p) for p in _lsof("-t", str(root / "lock")) if p.strip()), None)
    others = [p for p in pids if p != server]
    if server is None:
        return Session(None, [], others)
    sockets = _unix_sockets([server, *others])
    ends = sockets.get(server, (set(), set()))[0]
    live = [p for p in others if sockets.get(p, (set(), set()))[1] & ends]
    return Session(server, live, [p for p in others if p not in live])


def ensure_session(cx: CrossOverLauncher, wait: float = 30) -> Session:
    """Clear processes stranded by a dead wineserver and keep a live one outside any game.

    Wine starts the server as a child of the first Wine process. When that is a game, stopping the
    game's process group kills the server, the rest of the bottle is stranded, and the next launch
    starts a second Steam beside the stranded one.
    """

    session = bottle_session(cx)
    for pid in session.orphans:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    if session.server is None:
        subprocess.Popen(
            [str(cx.wineserver), "-p"],
            env={**os.environ, "WINEPREFIX": str(cx.bottle_path())},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + wait
        while bottle_session(cx).server is None and time.monotonic() < deadline:
            time.sleep(0.2)
    return bottle_session(cx)


def ensure_steam(cx: CrossOverLauncher, wait: float = 60) -> None:
    """Start the bottle's Steam client in the background unless it is already running."""

    ensure_session(cx)
    if steam_running(cx):
        return
    log_path = logs_dir() / f"steam-{cx.bottle}.log"
    with log_path.open("ab") as out:
        subprocess.Popen(
            cx.wrap([cx.steam_exe, *STEAM_FLAGS]),
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    deadline = time.monotonic() + wait
    while not steam_running(cx) and time.monotonic() < deadline:
        time.sleep(1)


def steam_running(cx: CrossOverLauncher) -> bool:
    """Whether a Steam attached to the bottle's live wineserver is running (orphans don't count)."""

    live = bottle_session(cx).live
    if not live:
        return False
    commands = subprocess.run(
        ["ps", "-o", "command=", "-p", ",".join(map(str, live))],
        capture_output=True,
        text=True,
    ).stdout
    return "steam\\steam.exe" in commands.lower()


MAC_STEAM_APPS = [Path("/Applications/Steam.app"), Path("~/Applications/Steam.app")]


def native_steam_exe() -> str | None:
    """This machine's own Steam client (not a bottle's), if installed."""

    system = host_os()
    if system is Platform.MACOS:
        for app in MAC_STEAM_APPS:
            exe = app.expanduser() / "Contents/MacOS/steam_osx"
            if exe.is_file():
                return str(exe)
        return None
    if system is Platform.WINDOWS:
        from vidyagym.launch.launchers import WINDOWS_STEAM_EXE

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
    command = (
        ["open", "-g", "-a", str(Path(exe).parents[2])]
        if host_os() is Platform.MACOS
        else [exe, "-silent"]
    )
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


def mac_libraries() -> list[Path]:
    """Root folders of every Steam library on this Mac that holds an installed game."""

    roots: list[Path] = []
    for game in _steam_games():
        root = Path(game["path"]).parents[2]
        if root not in roots:
            roots.append(root)
    return roots


def link_libraries(cx: CrossOverLauncher) -> list[Path]:
    """Add the Mac Steam libraries to the bottle's Steam; returns the newly linked roots."""

    path = cx.to_host_path(cx.steam_dir) / "steamapps" / "libraryfolders.vdf"
    data = _vdf(path.read_text(encoding="utf-8")) if path.is_file() else {}
    folders = data.setdefault(
        "libraryfolders", {"0": {"path": cx.steam_dir, "label": "", "apps": {}}}
    )
    linked = {
        entry.get("path") for entry in folders.values() if isinstance(entry, dict)
    }
    added = []
    for root in mac_libraries():
        windows = cx.windows_path(root)
        if windows in linked:
            continue
        index = str(max((int(k) for k in folders if k.isdigit()), default=-1) + 1)
        folders[index] = {"path": windows, "label": "", "apps": {}}
        added.append(root)
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_vdf(data) + "\n", encoding="utf-8")
    return added


def dump_vdf(data: dict[str, Any], depth: int = 0) -> str:
    pad = "\t" * depth
    lines = []
    for key, value in data.items():
        if isinstance(value, dict):
            body = dump_vdf(value, depth + 1)
            lines += [f'{pad}"{key}"', pad + "{", *([body] if body else []), pad + "}"]
        else:
            lines.append(
                f'{pad}"{key}"\t\t"{str(value).replace(chr(92), chr(92) * 2)}"'
            )
    return "\n".join(lines)


def _vdf(text: str) -> dict[str, Any]:
    from vidyagym.vendor.universal_modder.um.scan import _vdf as parse

    return parse(text)


def _steam_games() -> list[dict[str, Any]]:
    from vidyagym.vendor.universal_modder.um.scan import steam_games

    return [g for g in steam_games() if g.get("store") == "steam"]


def _mac_app(app_id: int) -> dict[str, Any] | None:
    return next((g for g in _steam_games() if g.get("appid") == str(app_id)), None)


def _linked_libraries(cx: CrossOverLauncher) -> set[str]:
    path = cx.to_host_path(cx.steam_dir) / "steamapps" / "libraryfolders.vdf"
    if not path.is_file():
        return set()
    folders = _vdf(path.read_text(encoding="utf-8")).get("libraryfolders", {})
    return {e.get("path") for e in folders.values() if isinstance(e, dict)}


def _logged_in(cx: CrossOverLauncher) -> bool:
    path = cx.to_host_path(cx.steam_dir) / "config" / "loginusers.vdf"
    if not path.is_file():
        return False
    return bool(_vdf(path.read_text(encoding="utf-8")).get("users"))


def _download_steam_setup(log: Callable[[str], None]) -> Path:
    target = home() / "cache" / "SteamSetup.exe"
    if not target.is_file():
        log(f"downloading {STEAM_SETUP_URL}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(STEAM_SETUP_URL, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def _run(command: list[str], timeout: float = 300) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-1500:]
        raise SetupError(f"{command[0]} exited {result.returncode}: {tail}")
