"""Launch methods: the named ways a package's game can be started on this host.

A method is a launcher (native or Proton) plus a Steam mode:

- `none`: run the launch command.
- `env`: run the launch command ourselves, with the right Steam client running and `SteamAppId`
  set, so the game initializes Steamworks as if Steam had started it. VidyaGym keeps the
  process: logs, stop and the save guard all work.
- `client`: the Steam client starts the game; VidyaGym then finds its process by the game
  directory to stop it and undo its changes. No extra environment.

`vidyagym host methods <id>` lists them with whether each works here and why not; the manifest's
`launch_via` (or `--via`) picks one, `auto` picks the first available in `METHODS` order.
"""

from __future__ import annotations

import os
import typing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from vidyagym.runtime.launch.launchers import (
    LAUNCHERS,
    MATRIX,
    Launcher,
    UnsupportedPlatform,
    host_os,
)
from vidyagym.runtime.specs import LaunchSpec
from vidyagym.schemas import LaunchVia, Platform


class SteamMode(StrEnum):
    NONE = "none"
    ENV = "env"
    CLIENT = "client"


@dataclass(frozen=True)
class LaunchMethod:
    name: str
    launcher: str
    steam: SteamMode
    summary: str


METHODS = [
    LaunchMethod(
        "native-steam",
        "native",
        SteamMode.ENV,
        "run the launch command, with this machine's Steam running and SteamAppId set",
    ),
    LaunchMethod("native", "native", SteamMode.NONE, "run the launch command"),
    LaunchMethod(
        "proton-steam",
        "proton",
        SteamMode.ENV,
        "run it through umu/Proton, with Steam running and SteamAppId set",
    ),
    LaunchMethod("proton", "proton", SteamMode.NONE, "run it through umu/Proton"),
    LaunchMethod(
        "steam",
        "",
        SteamMode.CLIENT,
        "the Steam client starts the game (no extra environment)",
    ),
]
BY_NAME = {m.name: m for m in METHODS}
assert set(BY_NAME) | {"auto"} == set(typing.get_args(LaunchVia))

VIA_ENV = "VIDYAGYM_LAUNCH_VIA"
LAUNCHER_ENV = "VIDYAGYM_LAUNCHER"


def _runtime_spec(value: Any) -> LaunchSpec:
    if isinstance(value, LaunchSpec):
        return value
    projector = getattr(value, "launch_spec", None)
    if projector is None:
        raise TypeError("launch operations require a LaunchSpec")
    return projector()


@dataclass
class Choice:
    """One method for one package on this host."""

    method: LaunchMethod
    launcher: Launcher | None
    available: bool
    reason: str

    @property
    def name(self) -> str:
        return self.method.name

    def to_json(self, recommended: bool = False) -> dict[str, Any]:
        return {
            "method": self.name,
            "available": self.available,
            "recommended": recommended,
            "detail": self.reason,
        }


def _platform_launcher(spec: LaunchSpec, host: Platform) -> str | None:
    return MATRIX.get((spec.platform, host))


def _steam_client(launcher: Launcher) -> tuple[bool, str]:
    """Whether the Steam client this launcher's games talk to is installed."""

    from vidyagym.runtime.launch.runtime import native_steam_exe

    exe = native_steam_exe()
    return (True, f"Steam at {exe}") if exe else (False, "Steam is not installed here")


def evaluate(
    method: LaunchMethod, spec: LaunchSpec, host: Platform | None = None
) -> Choice:
    spec = _runtime_spec(spec)
    host = host or host_os()
    fits = _platform_launcher(spec, host)
    if fits is None:
        return Choice(
            method, None, False, f"a {spec.platform.value} game cannot run on {host.value}"
        )
    if method.steam is SteamMode.CLIENT:
        # Steam picks the runtime itself (on Linux, its own Proton).
        launcher_name = "native"
    else:
        launcher_name = method.launcher
        if launcher_name != fits:
            return Choice(
                method,
                None,
                False,
                f"platform {spec.platform.value} runs through {fits} on {host.value}",
            )
    launcher = LAUNCHERS[launcher_name]()
    ok, detail = launcher.available()
    if not ok:
        return Choice(method, launcher, False, detail)
    if method.steam is not SteamMode.CLIENT and not spec.command:
        return Choice(method, launcher, False, "vidyagym.yaml has no launch command")
    if method.steam is SteamMode.NONE:
        return Choice(method, launcher, True, method.summary)
    if spec.steam_app is None:
        return Choice(method, launcher, False, "no steam_app in vidyagym.yaml")
    ok, detail = _steam_client(launcher)
    if not ok:
        return Choice(method, launcher, False, detail)
    if method.steam is SteamMode.CLIENT:
        if not any(path.is_dir() for path in spec.game_dirs):
            return Choice(
                method, launcher, False, "game_dir not found (needed to find the game process)"
            )
    summary = method.summary.replace("SteamAppId", f"SteamAppId={spec.steam_app}")
    return Choice(method, launcher, True, summary)


def choices(spec: LaunchSpec, host: Platform | None = None) -> list[Choice]:
    spec = _runtime_spec(spec)
    return [evaluate(method, spec, host) for method in METHODS]


def recommended(spec: LaunchSpec, host: Platform | None = None) -> Choice | None:
    return next((choice for choice in choices(spec, host) if choice.available), None)


def methods_json(spec: LaunchSpec, host: Platform | None = None) -> dict[str, Any]:
    """`vidyagym host methods <id>`: every method, whether it works here, and the pick."""

    spec = _runtime_spec(spec)
    found = choices(spec, host)
    best = next((c for c in found if c.available), None)
    configured = spec.launch_via
    return {
        "id": spec.id,
        "launch_via": configured,
        "recommended": best.name if best else None,
        "methods": [c.to_json(c is best) for c in found],
    }


def resolve(
    spec: LaunchSpec,
    via: str | None = None,
    *,
    launcher: str | None = None,
    host: Platform | None = None,
) -> Choice:
    """The method a launch uses: `via`, else `launcher` (a launcher name), else
    $VIDYAGYM_LAUNCH_VIA / $VIDYAGYM_LAUNCHER, else the manifest's `launch_via`; `auto` is the
    recommended one. A launcher name means its best available method; a method name is exact."""

    from vidyagym.runtime.launch.game import LaunchError

    spec = _runtime_spec(spec)
    family_of = None
    if via:
        wanted = via
    elif launcher:
        wanted, family_of = launcher, launcher
    elif os.environ.get(VIA_ENV):
        wanted = os.environ[VIA_ENV]
    elif os.environ.get(LAUNCHER_ENV):
        wanted = family_of = os.environ[LAUNCHER_ENV]
    else:
        wanted = spec.launch_via
    found = choices(spec, host)
    if wanted == "auto":
        best = next((c for c in found if c.available), None)
        if best is None:
            raise LaunchError(
                f"{spec.id}: no launch method works here:\n"
                + "\n".join(f"  {c.name}: {c.reason}" for c in found)
            )
        return best
    if family_of is not None:
        if family_of not in LAUNCHERS:
            raise UnsupportedPlatform(
                f"unknown launcher {family_of!r}; choose from {', '.join(LAUNCHERS)}"
            )
        family = [c for c in found if c.method.launcher == family_of]
        best = next((c for c in family if c.available), None)
        if best is None:
            raise LaunchError(f"{spec.id}: {wanted}: {family[-1].reason}")
        return best
    if wanted not in BY_NAME:
        raise UnsupportedPlatform(
            f"unknown launch method {wanted!r}; choose from {', '.join(BY_NAME)}"
        )
    choice = next(c for c in found if c.name == wanted)
    if not choice.available:
        raise LaunchError(f"{spec.id}: launch method {wanted} unavailable: {choice.reason}")
    return choice


def game_processes(game_dir: Path, exclude: set[int] = frozenset()) -> list[int]:
    """Processes whose command line runs something inside `game_dir`, oldest first."""

    import subprocess

    names = [str(game_dir), str(game_dir).replace("/", "\\")]
    out = subprocess.run(
        ["ps", "-axo", "pid=,command="], capture_output=True, text=True
    ).stdout
    pids = []
    for line in out.splitlines():
        pid, _, command = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) in exclude or int(pid) == os.getpid():
            continue
        if "-applaunch" in command or "steam://" in command:
            continue
        if any(name in command for name in names):
            pids.append(int(pid))
    return sorted(pids)


__all__ = [
    "BY_NAME",
    "METHODS",
    "Choice",
    "LaunchMethod",
    "SteamMode",
    "choices",
    "evaluate",
    "format_methods",
    "game_processes",
    "methods_json",
    "recommended",
    "resolve",
]


def format_methods(result: dict[str, Any]) -> list[str]:
    """Format `methods_json()` output for human display."""
    lines = []
    for method in result["methods"]:
        mark = "yes" if method["available"] else "no "
        rec = "  (recommended)" if method["recommended"] else ""
        lines.append(f"{method['method']:16} {mark}  {method['detail']}{rec}")
    lines.append(f"launch_via in vidyagym.yaml: {result['launch_via']}")
    return lines
