"""Find installed games and everything VidyaGym needs to know about one.

`vidyagym games list` lists Steam, Epic and Xbox installs; `vidyagym games scan <name|path>` is the
inventory of one game: store and app id, install path, the platform its binaries are built for
and the executable to launch, engine and runtime, anti-cheat, mod loaders and folders, save and
settings folders, modding routes (with the playbook to read), and the launch methods that work on
this host. It combines universal-modder's `um scan` with VidyaGym's own executable detection and
launch methods. Everything here is read-only. In the sandbox, `vidyagym.host` runs it on the host.
"""

from __future__ import annotations

import contextlib
import io
import plistlib
import re
from pathlib import Path
from typing import Any

from vidyagym.launch.detect import detect_game
from vidyagym.package.manifest import Manifest

NOT_THE_GAME = re.compile(
    r"crash|unins|redist|setup|install|helper|report|update|dxweb|dotnet|prereq|"
    r"anticheat|beservice|launcher",
    re.I,
)
KIND = {"windows": "windows-exe", "macos": "macos-exe", "linux": "linux-exe"}


class GameNotFound(LookupError):
    pass


def _um() -> Any:
    from vidyagym.vendor.universal_modder.um import scan

    return scan


def _quietly(call: Any, *args: Any) -> Any:
    """Run a `um` function; its `die()` prints and exits, which becomes `GameNotFound`."""

    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return call(*args)
    except SystemExit:
        raise GameNotFound(err.getvalue().strip().removeprefix("um: ")) from None


def list_games() -> list[dict[str, Any]]:
    """Installed games: store, app id, name, install path (and Workshop folder for Steam)."""

    return sorted(_um().all_games(), key=lambda g: (g.get("name") or "").lower())


def resolve(query: str) -> dict[str, Any]:
    """An installed game by (fuzzy) name, app id, or install folder."""

    return _quietly(_um().resolve_game, query)


def _compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _bundle_executables(root: Path) -> list[tuple[str, int]]:
    """`X.app/Contents/MacOS/<CFBundleExecutable>` for the app bundles at the top of `root`."""

    found = []
    for app in sorted([*root.glob("*.app"), *root.glob("*/*.app")]):
        try:
            name = plistlib.loads((app / "Contents/Info.plist").read_bytes())[
                "CFBundleExecutable"
            ]
        except (OSError, KeyError, plistlib.InvalidFileException, ValueError):
            continue
        exe = app / "Contents/MacOS" / name
        if exe.is_file():
            found.append((exe.relative_to(root).as_posix(), exe.stat().st_size))
    return found


def main_executable(root: Path, detection: dict[str, Any]) -> str | None:
    """The executable that starts the game, relative to `root`: an app bundle's executable for
    macOS (and Java) games, else the largest one that isn't a launcher, crash handler,
    installer or redist (one named like the install folder wins)."""

    platform = detection.get("platform")
    candidates = _bundle_executables(root) if platform in ("macos", "any") else []
    if not candidates:
        candidates = [
            (e["path"], e["size"])
            for e in detection.get("evidence", [])
            if e["kind"] == KIND.get(platform or "") and not e["launcher"]
        ]
    candidates = [c for c in candidates if not NOT_THE_GAME.search(Path(c[0]).name)]
    if not candidates:
        return None
    folder = _compact(root.name)
    named = [c for c in candidates if _compact(Path(c[0]).stem) == folder]
    return max(named or candidates, key=lambda c: c[1])[0]


def draft_manifest(report: dict[str, Any]) -> Manifest:
    """The vidyagym.yaml fields a scan determines (used for launch methods and `vidyagym new`)."""

    appid = report.get("appid")
    exe = report.get("executable")
    return Manifest(
        id="scan",
        platform=report.get("platform") or "any",
        port=7777,
        tasks={"main": "scan"},
        game_dir=[report["path"]],
        steam_app=int(appid) if report.get("store") == "steam" and str(appid).isdigit() else None,
        launch=[f"{{game_dir}}/{exe}"] if exe else None,
        settings_dirs=report.get("settings_dirs", []),
    )


def scan_game(query: str) -> dict[str, Any]:
    """`um scan` plus platform, the executable, settings folders, and launch methods."""

    from vidyagym.launch.methods import methods_json
    from vidyagym.package.scaffold import portable_path

    report = _quietly(_um().scan, query)
    root = Path(report["path"])
    detection = detect_game(root)
    userdata = [str(Path(r)) for r in _steam_userdata()]
    report.update(
        platform=detection["platform"] or "any",
        platform_confidence=detection["confidence"],
        executable=main_executable(root, detection),
        binaries=detection["evidence"][:8],
        settings_dirs=[
            portable_path(s)
            for s in report.get("saves", [])
            if not any(s.startswith(u) for u in userdata)
        ],
    )
    launch = methods_json(draft_manifest(report))
    report["launch_methods"] = launch["methods"]
    report["recommended_method"] = launch["recommended"]
    return report


def _steam_userdata() -> list[Path]:
    from vidyagym.launch.guard import steam_userdata_roots

    return steam_userdata_roots()


def format_scan(report: dict[str, Any]) -> str:
    engine = report["engine"]
    details = ", ".join(
        f"{k}={v}" for k, v in engine.items() if k not in ("key", "label", "confidence", "evidence")
    )
    store = f"  ({report['store']} {report['appid']})" if report.get("store") else ""
    lines = [
        f"{report['name']}{store}",
        f"  path:       {report['path']}",
        f"  platform:   {report['platform']} ({report['platform_confidence']})",
        f"  executable: {report['executable'] or 'not found; set launch yourself'}",
        f"  engine:     {engine['label']} [{engine['confidence']}%]"
        + (f"  {details}" if details else ""),
    ]
    if report.get("other_engine_signals"):
        lines.append(
            "  also:       "
            + "; ".join(
                f"{o['key']} ({', '.join(map(str, o['evidence'][:1]))})"
                for o in report["other_engine_signals"]
            )
        )
    lines += [
        f"  anti-cheat: {', '.join(report['anti_cheat']) or 'none found'}",
        f"  loaders:    {', '.join(report['mod_loaders_installed']) or 'none installed'}",
    ]
    if report.get("mod_folders"):
        lines.append(f"  mod dirs:   {', '.join(report['mod_folders'])}")
    if report.get("workshop"):
        lines.append(f"  workshop:   {report['workshop']}")
    lines.append(
        "  settings:   " + (", ".join(report["settings_dirs"]) or "none found; look for them")
    )
    lines.append("  launch:")
    for m in report["launch_methods"]:
        if m["method"].endswith("-steam") and m["detail"].startswith("platform "):
            continue
        mark = "yes" if m["available"] else "no "
        rec = " (recommended)" if m["recommended"] else ""
        lines.append(f"    {m['method']:16} {mark}  {m['detail']}{rec}")
    lines.append("  routes:")
    for i, route in enumerate(report["routes"], 1):
        lines.append(
            f"    {i}. {route['route']}  ({route['why']}; read references/engines/{route['playbook']})"
        )
    lines += [f"  WARNING:    {w}" for w in report.get("warnings", [])]
    return "\n".join(lines)


__all__ = [
    "GameNotFound",
    "draft_manifest",
    "format_scan",
    "list_games",
    "main_executable",
    "resolve",
    "scan_game",
]
