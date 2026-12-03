"""Find installed games and everything VidyaGym needs to know about one.

`vidyagym games list` lists discovered store, launcher, and standalone OS installs;
`vidyagym games search <query>` searches across store libraries and platform game roots;
`vidyagym games scan <name|path>` inventories one game: store and app id, install path, the
platform its binaries are built for and the executable to launch, engine and runtime, anti-cheat,
mod loaders and folders, save and settings folders, modding routes (with the playbook to read),
and the launch methods that work on this host. Everything here is read-only. In the sandbox,
`vidyagym.host` runs it on the host.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import plistlib
import re
import subprocess
from pathlib import Path
from typing import Any

from vidyagym.runtime.launch.detect import detect_game, is_auxiliary_executable
from vidyagym.runtime.launch.launchers import LAUNCHERS, MATRIX, host_os
from vidyagym.schemas import Platform

NOT_THE_GAME = re.compile(
    r"crash|unins|redist|setup|install|helper|report|update|dxweb|dotnet|prereq|"
    r"anticheat|beservice|launcher",
    re.I,
)
LAUNCHER_BUNDLE_IDS = (
    "com.mojang.minecraftlauncher",
    "com.valvesoftware.steam",
    "com.epicgames.EpicGamesLauncher",
    "com.gog.galaxy",
    "com.heroicgameslauncher.hgl",
    "org.prismlauncher.PrismLauncher",
    "com.modrinth.theseus",
    "io.itch.itch",
    "net.battle.app",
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


def _compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def _win_appdata(home: Path) -> Path:
    env = os.environ.get("APPDATA")
    if env and _is_real_home(home):
        return Path(env)
    return home / "AppData/Roaming"


def _win_localappdata(home: Path) -> Path:
    env = os.environ.get("LOCALAPPDATA")
    if env and _is_real_home(home):
        return Path(env)
    return home / "AppData/Local"


def _is_real_home(home: Path) -> bool:
    env_home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
    if not env_home:
        return True
    try:
        return home.resolve() == Path(env_home).resolve()
    except OSError:
        return False


def system_game_roots(host: Platform | None = None, home: Path | None = None) -> list[Path]:
    """System-wide application/game directories outside `$HOME` for `host`."""

    host = host or host_os()
    home = home or Path.home()
    extra = os.environ.get("VIDYAGYM_GAME_ROOTS")
    if extra:
        return [Path(p).expanduser() for p in extra.split(os.pathsep) if p.strip()]
    if not _is_real_home(home):
        return []
    if host is Platform.MACOS:
        return [Path("/Applications")]
    if host is Platform.LINUX:
        return [Path("/opt"), Path("/usr/local/games"), Path("/usr/games")]
    roots = [Path(r"C:\Games"), Path(r"D:\Games")]
    for var in ("ProgramFiles", "ProgramFiles(x86)"):
        val = os.environ.get(var)
        if val:
            roots.append(Path(val))
    return roots


def _read_instance_name(instance_dir: Path) -> str:
    cfg = instance_dir / "instance.cfg"
    if cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("name="):
                    value = line.partition("=")[2].strip()
                    if value:
                        return value
        except OSError:
            pass
    return instance_dir.name


def _minecraft_games(host: Platform, home: Path) -> list[dict[str, Any]]:
    """Official Minecraft Java data folders, PrismLauncher/MultiMC instances, and Modrinth profiles."""

    found: list[dict[str, Any]] = []
    if host is Platform.MACOS:
        official = home / "Library/Application Support/minecraft"
        prism_roots = [
            home / "Library/Application Support/PrismLauncher/instances",
            home / "Library/Application Support/ManyMC/instances",
        ]
        modrinth_roots = [home / "Library/Application Support/ModrinthApp/profiles"]
    elif host is Platform.LINUX:
        official = home / ".minecraft"
        prism_roots = [
            home / ".local/share/PrismLauncher/instances",
            home / ".var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher/instances",
            home / ".local/share/multimc/instances",
        ]
        modrinth_roots = [home / ".local/share/ModrinthApp/profiles"]
    else:
        appdata = _win_appdata(home)
        official = appdata / ".minecraft"
        prism_roots = [appdata / "PrismLauncher/instances"]
        modrinth_roots = [appdata / "ModrinthApp/profiles"]

    if official.is_dir() and (
        (official / "versions").is_dir() or (official / "launcher_profiles.json").is_file()
    ):
        found.append(
            {
                "store": "minecraft",
                "appid": "java",
                "name": "Minecraft",
                "path": str(official),
                "workshop": None,
            }
        )

    for root in prism_roots:
        if not root.is_dir():
            continue
        for inst in sorted(root.iterdir()):
            if not inst.is_dir() or inst.name.startswith("."):
                continue
            mc_dir = inst / ".minecraft"
            if not mc_dir.is_dir():
                mc_dir = inst / "minecraft"
            if mc_dir.is_dir():
                label = _read_instance_name(inst)
                found.append(
                    {
                        "store": "prism",
                        "appid": inst.name,
                        "name": f"Minecraft ({label})",
                        "path": str(mc_dir),
                        "workshop": None,
                    }
                )

    for root in modrinth_roots:
        if not root.is_dir():
            continue
        for prof in sorted(root.iterdir()):
            if not prof.is_dir() or prof.name.startswith("."):
                continue
            if (prof / "mods").is_dir() or (prof / "options.txt").is_file():
                found.append(
                    {
                        "store": "modrinth",
                        "appid": prof.name,
                        "name": f"Minecraft ({prof.name})",
                        "path": str(prof),
                        "workshop": None,
                    }
                )
    return found


def _launcher_games(host: Platform, home: Path) -> list[dict[str, Any]]:
    """Heroic (GOG + Epic on macOS/Linux/Windows) and itch.io installs."""

    found: list[dict[str, Any]] = []
    if host is Platform.MACOS:
        heroic = home / "Library/Application Support/heroic"
        itch = home / "Library/Application Support/itch/apps"
    elif host is Platform.LINUX:
        heroic = home / ".config/heroic"
        itch = home / ".config/itch/apps"
    else:
        appdata = _win_appdata(home)
        heroic = appdata / "heroic"
        itch = appdata / "itch/apps"

    gog_installed = heroic / "gog_store/installed.json"
    if gog_installed.is_file():
        try:
            items = json.loads(gog_installed.read_text(encoding="utf-8")).get("installed", [])
        except (OSError, ValueError, AttributeError):
            items = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            path = Path(str(item.get("install_path") or ""))
            if path.is_dir():
                found.append(
                    {
                        "store": "gog",
                        "appid": item.get("appName"),
                        "name": item.get("title") or path.name,
                        "path": str(path),
                        "workshop": None,
                    }
                )

    legendary = heroic / "legendaryConfig/legendary/installed.json"
    if legendary.is_file():
        try:
            items = json.loads(legendary.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            items = {}
        for app_name, item in (items.items() if isinstance(items, dict) else ()):
            if not isinstance(item, dict):
                continue
            path = Path(str(item.get("install_path") or ""))
            if path.is_dir():
                found.append(
                    {
                        "store": "epic",
                        "appid": item.get("app_name") or app_name,
                        "name": item.get("title") or path.name,
                        "path": str(path),
                        "workshop": None,
                    }
                )

    if itch.is_dir():
        for sub in sorted(itch.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                found.append(
                    {
                        "store": "itch",
                        "appid": None,
                        "name": sub.name,
                        "path": str(sub),
                        "workshop": None,
                    }
                )
    return found


def _macos_bundle_info(app: Path) -> dict[str, Any] | None:
    import xml.parsers.expat

    plist = app / "Contents/Info.plist"
    if not plist.is_file():
        return None
    try:
        data = plistlib.loads(plist.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError, xml.parsers.expat.ExpatError):
        return None
    return data if isinstance(data, dict) else None


def _is_launcher_bundle(app: Path, info: dict[str, Any] | None = None) -> bool:
    if NOT_THE_GAME.search(app.stem):
        return True
    info = info if info is not None else _macos_bundle_info(app)
    if not info:
        return False
    bundle_id = str(info.get("CFBundleIdentifier") or "")
    if any(bundle_id == known or bundle_id.startswith(known + ".") for known in LAUNCHER_BUNDLE_IDS):
        return True
    return "launcher" in bundle_id.lower()


def _looks_like_game_dir(path: Path) -> bool:
    if not path.is_dir() or NOT_THE_GAME.search(path.stem):
        return False
    if path.suffix == ".app":
        info = _macos_bundle_info(path)
        if not info or _is_launcher_bundle(path, info):
            return False
        exe_name = str(info.get("CFBundleExecutable") or "")
        return bool(exe_name and (path / "Contents/MacOS" / exe_name).is_file())
    if (path / "versions").is_dir() and (path / "libraries").is_dir():
        return True
    detection = detect_game(path)
    return detection.get("platform") is not None


def _standalone_games(host: Platform, home: Path) -> list[dict[str, Any]]:
    """Games in `~/Games` and macOS `.app` bundles categorized as games."""

    found: list[dict[str, Any]] = []
    games_dir = home / "Games"
    if games_dir.is_dir():
        for entry in sorted(games_dir.iterdir()):
            if entry.name.startswith(".") or not _looks_like_game_dir(entry):
                continue
            label = entry.stem if entry.suffix == ".app" else entry.name
            found.append(
                {
                    "store": "standalone",
                    "appid": None,
                    "name": label,
                    "path": str(entry),
                    "workshop": None,
                }
            )

    if host is Platform.MACOS:
        app_roots = [home / "Applications", *system_game_roots(host, home)]
        for root in app_roots:
            if not root.is_dir():
                continue
            for app in sorted(root.glob("*.app")):
                info = _macos_bundle_info(app)
                if not info or _is_launcher_bundle(app, info):
                    continue
                category = str(info.get("LSApplicationCategoryType") or "")
                if "public.app-category.games" not in category:
                    continue
                exe_name = str(info.get("CFBundleExecutable") or "")
                if not exe_name or not (app / "Contents/MacOS" / exe_name).is_file():
                    continue
                display = str(
                    info.get("CFBundleDisplayName") or info.get("CFBundleName") or app.stem
                )
                found.append(
                    {
                        "store": "macos-app",
                        "appid": info.get("CFBundleIdentifier"),
                        "name": display,
                        "path": str(app),
                        "workshop": None,
                    }
                )
    return found


def _dedupe_games(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for game in entries:
        raw_path = game.get("path")
        if not raw_path:
            continue
        try:
            key = str(Path(raw_path).resolve())
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        unique.append(game)
    return unique


def list_games() -> list[dict[str, Any]]:
    """Installed games across stores, launchers, and OS game directories."""

    host = host_os()
    home = Path.home()
    entries = (
        list(_um().all_games())
        + _minecraft_games(host, home)
        + _launcher_games(host, home)
        + _standalone_games(host, home)
    )
    return sorted(_dedupe_games(entries), key=lambda g: (g.get("name") or "").lower())


def _match_rank(game: dict[str, Any], q_compact: str, q_tokens: list[str], raw: str) -> tuple[int, int, str] | None:
    name = str(game.get("name") or "")
    appid = str(game.get("appid") or "")
    folder = Path(str(game.get("path") or "")).stem
    name_compact = _compact(name)
    folder_compact = _compact(folder)
    haystack_tokens = set(_tokens(f"{name} {folder} {game.get('store') or ''}"))

    if name_compact == q_compact or (appid and appid.lower() == raw.lower()):
        return (0, len(name), name.lower())
    if q_tokens and _tokens(name)[: len(q_tokens)] == q_tokens:
        return (1, len(name), name.lower())
    if q_compact and (name_compact.startswith(q_compact) or folder_compact == q_compact):
        return (2, len(name), name.lower())
    if q_tokens and all(tok in haystack_tokens for tok in q_tokens):
        return (3, len(name), name.lower())
    if q_compact and q_compact in (name_compact + folder_compact):
        return (4, len(name), name.lower())
    return None


def _candidate_search_roots(host: Platform, home: Path) -> list[Path]:
    roots = [home / "Games"]
    if host is Platform.MACOS:
        roots += [
            home / "Applications",
            home / "Library/Application Support",
            *system_game_roots(host, home),
        ]
    elif host is Platform.LINUX:
        roots += [
            home / ".local/share",
            *system_game_roots(host, home),
        ]
    else:
        roots += [
            _win_localappdata(home) / "Programs",
            _win_appdata(home),
            *system_game_roots(host, home),
        ]
    return [r for r in roots if r.is_dir()]


def _spotlight_candidates(query: str, host: Platform, home: Path) -> list[Path]:
    if host is not Platform.MACOS or not _is_real_home(home):
        return []
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "", query).strip()
    if len(safe) < 2:
        return []
    expr = (
        f'kMDItemContentType == "com.apple.application-bundle" && '
        f'kMDItemDisplayName == "*{safe}*"cd'
    )
    try:
        out = subprocess.run(
            ["mdfind", expr],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [Path(line.strip()) for line in out.splitlines()[:20] if line.strip()]


def _fallback_search(query: str, host: Platform, home: Path) -> list[dict[str, Any]]:
    """Targeted scan of platform game roots when an install isn't in a store manifest."""

    q_compact = _compact(query)
    q_tokens = _tokens(query)
    if not q_compact:
        return []

    candidates: list[Path] = []
    for root in _candidate_search_roots(host, home):
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name.startswith(".") or not child.is_dir():
                continue
            c_compact = _compact(child.stem if child.suffix == ".app" else child.name)
            c_tokens = set(_tokens(child.name))
            if (
                q_compact in c_compact
                or c_compact in q_compact
                or (q_tokens and all(tok in c_tokens for tok in q_tokens))
            ):
                candidates.append(child)

    candidates.extend(_spotlight_candidates(query, host, home))

    hits: list[dict[str, Any]] = []
    for cand in candidates:
        if not _looks_like_game_dir(cand):
            continue
        label = cand.stem if cand.suffix == ".app" else cand.name
        hits.append(
            {
                "store": "macos-app" if cand.suffix == ".app" else "standalone",
                "appid": None,
                "name": label,
                "path": str(cand),
                "workshop": None,
            }
        )
    return _dedupe_games(hits)


def search_games(query: str = "") -> list[dict[str, Any]]:
    """Search installed games across stores, launchers, and platform game roots."""

    raw = query.strip()
    if not raw:
        return list_games()
    q_compact = _compact(raw)
    q_tokens = _tokens(raw)
    indexed = list_games()

    scored: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    for game in indexed:
        rank = _match_rank(game, q_compact, q_tokens, raw)
        if rank is not None:
            scored.append((rank, game))

    fallback = _fallback_search(raw, host_os(), Path.home())
    seen_paths = {str(Path(g["path"]).resolve()) for _, g in scored}
    for game in fallback:
        resolved = str(Path(game["path"]).resolve())
        if resolved in seen_paths:
            continue
        rank = _match_rank(game, q_compact, q_tokens, raw) or (5, len(game["name"]), game["name"].lower())
        scored.append((rank, game))
        seen_paths.add(resolved)

    scored.sort(key=lambda item: item[0])
    return [game for _, game in scored]


def resolve(query: str) -> dict[str, Any]:
    """An installed game by (fuzzy) name, app id, or install folder."""

    expanded = Path(_um().to_posix(query)).expanduser()
    if expanded.is_dir():
        target = expanded.resolve()
        for game in list_games():
            try:
                if Path(game["path"]).resolve() == target:
                    return game
            except OSError:
                continue
        return {"store": None, "appid": None, "name": expanded.name, "path": str(expanded)}

    hits = search_games(query)
    if not hits:
        raise GameNotFound(
            f"no installed game matches {query!r}; pass the install folder instead "
            "(`vidyagym games list` shows discovered installs)"
        )
    return hits[0]


def _bundle_executables(root: Path) -> list[tuple[str, int]]:
    """`X.app/Contents/MacOS/<CFBundleExecutable>` for `.app` roots or top-level bundles."""

    found: list[tuple[str, int]] = []
    bundles = [root] if root.suffix == ".app" else sorted([*root.glob("*.app"), *root.glob("*/*.app")])
    for app in bundles:
        info = _macos_bundle_info(app)
        if not info:
            continue
        name = str(info.get("CFBundleExecutable") or "")
        if not name:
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
    candidates = [
        c
        for c in candidates
        if not NOT_THE_GAME.search(Path(c[0]).name) and not is_auxiliary_executable(c[0])
    ]
    if not candidates:
        return None
    folder = _compact(root.stem if root.suffix == ".app" else root.name)
    named = [c for c in candidates if _compact(Path(c[0]).stem) == folder]
    return max(named or candidates, key=lambda c: c[1])[0]


def draft_manifest(report: dict[str, Any]) -> Any:
    """The vidyagym.yaml fields a scan determines (used for launch methods and `vidyagym new`)."""

    Manifest = importlib.import_module("vidyagym.package.manifest").Manifest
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


def _enrich_known_routes(report: dict[str, Any], display_name: str) -> None:
    um = _um()
    known = um.known_game(display_name.lower())
    if known is None and "minecraft" in display_name.lower():
        known = um.known_game("minecraft")
    if not known:
        return
    routes = list(report.get("routes") or [])
    if not any(r.get("playbook") == known[1] and r.get("route") == known[0] for r in routes):
        routes.insert(0, {"route": known[0], "playbook": known[1], "why": "known game"})
        report["routes"] = routes
        report["playbook"] = f"skills/mod-any-game/references/engines/{known[1]}"


def _platform_can_run_here(platform_name: str) -> tuple[bool, str | None]:
    host = host_os()
    try:
        game_platform = Platform(platform_name)
    except ValueError:
        return False, f"a {platform_name} game cannot run on this host"
    launcher_name = MATRIX.get((game_platform, host))
    if launcher_name is None:
        if game_platform is Platform.WINDOWS and host is Platform.MACOS:
            return False, "a windows game cannot run on macOS; use a Windows or Linux host"
        return False, f"a {platform_name} game cannot run on this host"
    ok, detail = LAUNCHERS[launcher_name]().available()
    return (True, None) if ok else (False, detail)


def scan_game(query: str) -> dict[str, Any]:
    """`um scan` plus platform, the executable, settings folders, and launch methods."""

    from vidyagym.runtime.launch.methods import methods_json

    portable_path = importlib.import_module("vidyagym.package.scaffold").portable_path
    game = resolve(query)
    report = _quietly(_um().scan, game["path"])
    if game.get("name"):
        report["name"] = game["name"]
    if game.get("store"):
        report["store"] = game["store"]
    if game.get("appid") is not None:
        report["appid"] = game["appid"]
    if game.get("workshop"):
        report["workshop"] = game["workshop"]
    _enrich_known_routes(report, report["name"])

    root = Path(report["path"])
    detection = detect_game(root)
    userdata = [str(Path(r)) for r in _steam_userdata()]
    saves = list(report.get("saves") or [])
    if report.get("store") in ("minecraft", "prism", "modrinth") and not saves:
        saves = [str(root)]
    report.update(
        platform=detection["platform"] or "any",
        platform_confidence=detection["confidence"],
        executable=main_executable(root, detection),
        binaries=detection["evidence"][:8],
        settings_dirs=[
            portable_path(s)
            for s in saves
            if not any(s.startswith(u) for u in userdata)
        ],
    )
    launch = methods_json(draft_manifest(report).launch_spec())
    report["launch_methods"] = launch["methods"]
    report["recommended_method"] = launch["recommended"]
    can_run, error = _platform_can_run_here(report["platform"])
    report["host_supported"] = launch["recommended"] is not None or (
        can_run and report["executable"] is None
    )
    if not report["host_supported"]:
        report["host_support_error"] = error or f"a {report['platform']} game cannot run on this host"
    return report


def _steam_userdata() -> list[Path]:
    from vidyagym.runtime.launch.guard import steam_userdata_roots

    return steam_userdata_roots()


def format_scan(report: dict[str, Any]) -> str:
    engine = report["engine"]
    details = ", ".join(
        f"{k}={v}" for k, v in engine.items() if k not in ("key", "label", "confidence", "evidence")
    )
    appid = f" {report['appid']}" if report.get("appid") else ""
    store = f"  ({report['store']}{appid})" if report.get("store") else ""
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
    if report.get("host_support_error"):
        lines.append(f"    unsupported: {report['host_support_error']}")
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


def format_games(games: list[dict[str, Any]]) -> list[str]:
    """Format installed-game discovery rows for human output."""
    if not games:
        return ["no installed games found"]
    return [
        f"{(game.get('store') or 'local'):10} {game.get('appid') or ''!s:>10}  {game['name']}  ->  {game['path']}"
        for game in games
    ]


__all__ = [
    "GameNotFound",
    "draft_manifest",
    "format_games",
    "format_scan",
    "list_games",
    "main_executable",
    "resolve",
    "scan_game",
    "search_games",
    "system_game_roots",
]
