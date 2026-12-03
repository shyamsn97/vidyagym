"""Steam runtime environment & client launch helpers (native Linux, macOS, Proton)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from vidyagym.runtime.launch.launchers import (
    Launcher,
    NativeLauncher,
    ProtonLauncher,
    host_os,
)
from vidyagym.runtime.specs import LaunchSpec
from vidyagym.schemas import Platform


def linux_steam_library_dirs(game_dir: Path | None = None) -> list[str]:
    """Steam's Linux runtime library directories (e.g. `ubuntu12_64`, `linux64`), if present."""
    candidates: list[Path] = []
    if game_dir is not None:
        for base in (game_dir, game_dir.resolve()):
            for parent in base.parents:
                if parent.name == "steamapps":
                    candidates.append(parent.parent)
                    break
    home = Path.home()
    candidates.extend(
        (
            home / ".local" / "share" / "Steam",
            home / ".steam" / "root",
            home / ".steam" / "steam",
        )
    )
    seen_roots: set[Path] = set()
    dirs: list[str] = []
    seen_dirs: set[str] = set()
    for root in candidates:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen_roots or not resolved.is_dir():
            continue
        seen_roots.add(resolved)
        for sub in ("ubuntu12_64", "linux64"):
            lib_dir = resolved / sub
            if lib_dir.is_dir():
                text = str(lib_dir)
                if text not in seen_dirs:
                    seen_dirs.add(text)
                    dirs.append(text)
        if dirs:
            break
    return dirs


class SteamRuntime:
    """Computes Steam environment variables and Steam client launch commands."""

    @staticmethod
    def environment(
        spec: LaunchSpec,
        launcher: Launcher,
        *,
        game_dir: Path | None = None,
        base_env: Mapping[str, str] | None = None,
        platform: Platform | None = None,
    ) -> dict[str, str]:
        """What a game started outside Steam needs to find its Steam app and runtime libs."""
        active_platform = platform if platform is not None else host_os()
        app = str(spec.steam_app)
        env = {"SteamAppId": app, "SteamGameId": app}
        if isinstance(launcher, ProtonLauncher) and "VIDYAGYM_UMU_GAMEID" not in os.environ:
            env.update({"GAMEID": f"umu-{app}", "STORE": "steam"})
        elif active_platform is Platform.LINUX and isinstance(launcher, NativeLauncher):
            extra = linux_steam_library_dirs(game_dir)
            if extra:
                existing_raw = (
                    base_env.get("LD_LIBRARY_PATH", "")
                    if base_env is not None
                    else os.environ.get("LD_LIBRARY_PATH", "")
                )
                parts = [p for p in existing_raw.split(":") if p]
                for item in extra:
                    if item not in parts:
                        parts.append(item)
                env["LD_LIBRARY_PATH"] = ":".join(parts)
        return env

    @staticmethod
    def client_command(
        spec: LaunchSpec,
        launcher: Launcher,
        args: Sequence[str] = (),
        *,
        platform: Platform | None = None,
    ) -> list[str]:
        """Ask the Steam client to start the game (returns once Steam accepts the request)."""
        active_platform = platform if platform is not None else host_os()
        app = str(spec.steam_app)
        if active_platform is Platform.MACOS:
            url = f"steam://run/{app}"
            if args:
                url += "//" + quote(" ".join(args)) + "/"
            return ["open", "-g", url]
        from vidyagym.runtime.launch.runtime import native_steam_exe

        return [native_steam_exe() or "steam", "-applaunch", app, *args]


__all__ = ["SteamRuntime", "linux_steam_library_dirs"]
