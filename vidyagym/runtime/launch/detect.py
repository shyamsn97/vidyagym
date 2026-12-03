"""Detect the host platform and what platform a game's binaries are built for.

Game detection reads file headers (magic bytes), never trusting names alone.
"""

from __future__ import annotations

import os
import platform as _platform
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from vidyagym.runtime.launch.launchers import LAUNCHERS, host_os

MAX_DEPTH = 6
MAX_FILES = 20000
MAX_SCAN_S = 15.0
SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "logs",
    "crash-reports",
    "screenshots",
    "shadercache",
    "htmlcache",
    "materials",
    "textures",
    "sounds",
    "audio",
    "movies",
    "videos",
    "locales",
    "localization",
    "translations",
}
LIBRARY_SUFFIXES = {".dll", ".dylib", ".jnilib", ".so", ".bundle", ".node"}
# Known non-executable asset/text/archive extensions skipped before opening files for magic bytes.
NON_EXECUTABLE_SUFFIXES = {
    ".vpk", ".pak", ".uasset", ".umap", ".uexp", ".ubulk",
    ".tga", ".png", ".jpg", ".jpeg", ".dds", ".bmp", ".webp", ".svg", ".ico", ".icns",
    ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".wma",
    ".mp4", ".webm", ".bik", ".bik2", ".avi", ".mov", ".mkv",
    ".ttf", ".otf", ".woff", ".woff2",
    ".txt", ".cfg", ".vcfg", ".ini", ".json", ".yaml", ".yml", ".toml", ".xml",
    ".html", ".htm", ".css", ".js", ".ts", ".md", ".rst", ".log", ".csv",
    ".vdf", ".acf", ".gi", ".res", ".kv", ".kv3", ".lmp", ".bsp", ".nav", ".ain", ".dem",
    ".lua", ".py", ".cs", ".c", ".h", ".cpp", ".hpp", ".java", ".class", ".nut", ".gnut",
    ".sh", ".bat", ".cmd", ".ps1", ".vbs",
    ".zip", ".gz", ".bz2", ".xz", ".7z", ".tar", ".rar",
    ".shader", ".hlsl", ".glsl", ".spv", ".pdb", ".dbg", ".map", ".plist", ".strings",
    ".vmat", ".vtex", ".vmdl", ".vsnd", ".vmesh", ".vpcf", ".vcd", ".vfont", ".pcf",
    ".sav", ".dat", ".db", ".sqlite", ".sqlite3", ".cache", ".bak", ".tmp", ".lock",
    ".a", ".lib", ".o", ".obj", ".exp", ".ilk", ".pch", ".csproj", ".sln", ".nupkg",
}

MACHO_THIN = {
    b"\xfe\xed\xfa\xce": ">",
    b"\xce\xfa\xed\xfe": "<",
    b"\xfe\xed\xfa\xcf": ">",
    b"\xcf\xfa\xed\xfe": "<",
}
MACHO_FAT = b"\xca\xfe\xba\xbe"
MH_EXECUTE = 2


def host_info() -> dict[str, Any]:
    """The machine VidyaGym runs on: OS, architecture, OS version, launchers."""

    system = host_os()
    if system.value == "macos":
        version = _platform.mac_ver()[0]
    else:
        version = _platform.release()
    launchers = {}
    for name, cls in LAUNCHERS.items():
        ok, detail = cls().available()
        launchers[name] = {"available": ok, "detail": detail}
    return {
        "os": system.value,
        "arch": _platform.machine(),
        "os_version": version,
        "launchers": launchers,
    }


def classify_file(path: Path) -> str | None:
    """`windows-exe`, `macos-exe`, `linux-exe`, `jar`, or None for anything else."""

    suffix = path.suffix.lower()
    if suffix == ".jar":
        return "jar"
    if (
        suffix in LIBRARY_SUFFIXES
        or suffix in NON_EXECUTABLE_SUFFIXES
        or suffix.endswith("_c")
    ):
        return None
    try:
        with path.open("rb") as handle:
            header = handle.read(28)
            if header[:2] == b"MZ":
                return "windows-exe" if suffix in {".exe", ".com", ""} else None
            if header[:4] == b"\x7fELF":
                return None if ".so." in path.name else "linux-exe"
            if header[:4] == MACHO_FAT and len(header) >= 28:
                # Java class files share this magic; their next word is a version >= 45,
                # a universal binary's is a small architecture count.
                if int.from_bytes(header[4:8], "big") >= 30:
                    return None
                offset = int.from_bytes(header[16:20], "big")
                handle.seek(offset)
                header = handle.read(16)
    except OSError:
        return None
    if header[:4] in MACHO_THIN and len(header) >= 16:
        endian = MACHO_THIN[header[:4]]
        filetype = int.from_bytes(header[12:16], "big" if endian == ">" else "little")
        return "macos-exe" if filetype == MH_EXECUTE else None
    return None


KIND_PLATFORM = {
    "windows-exe": "windows",
    "macos-exe": "macos",
    "linux-exe": "linux",
    "jar": "any",
}
# Store launchers, crash reporters, redistributables, and SDK importers sitting next to the game
# should not outweigh the real game binary.
AUXILIARY_WEIGHT = 0.05
AUXILIARY_EXECUTABLE = re.compile(
    r"launcher|crashhandler|crashreporter|crashpad|unins|redist|vcredist|dxweb|"
    r"setup|updater|source1import|importer|anticheat|beservice|prereq",
    re.I,
)


def is_auxiliary_executable(relative: str) -> bool:
    """True when `relative` is a launcher, crash reporter, installer, or SDK import tool."""

    return "launcher" in relative.lower() or bool(
        AUXILIARY_EXECUTABLE.search(Path(relative).name)
    )


def _engine_hints(path: Path, names: set[str]) -> set[str]:
    hints = set()
    if path.name.endswith("_Data") and (path / "globalgamemanagers").exists():
        hints.add("unity")
    if {"UnityPlayer.dll", "UnityPlayer.dylib", "UnityPlayer.so"} & names:
        hints.add("unity")
    if path.name == "Paks" and any(n.endswith(".pak") for n in names):
        hints.add("unreal")
    if any(n.endswith(".pck") for n in names):
        hints.add("godot")
    if "Terraria.exe" in names or "tModLoader.dll" in names:
        hints.add("xna/fna")
    if (
        {"libengine2.so", "engine2.dll", "libengine2.dylib", "cs2", "dota2"} & names
        or path.name == "linuxsteamrt64"
    ):
        hints.add("source2")
    return hints


def detect_game(path: str | Path) -> dict[str, Any]:
    """Guess the game's platform from executables under `path`, weighted by size."""

    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist")
    evidence: list[dict[str, Any]] = []
    hints: set[str] = set()
    scanned = 0

    def add(file: Path, kind: str, size: int) -> None:
        relative = str(file.relative_to(root)) if file != root else file.name
        launcher = "launcher" in relative.lower()
        auxiliary = is_auxiliary_executable(relative)
        evidence.append(
            {
                "path": relative,
                "kind": kind,
                "size": size,
                "launcher": launcher,
                "auxiliary": auxiliary,
            }
        )

    def size_of(file: Path) -> int:
        try:
            return file.stat().st_size
        except OSError:
            return 0

    if root.is_file():
        kind = classify_file(root)
        if kind:
            add(root, kind, size_of(root))
    else:
        deadline = time.monotonic() + MAX_SCAN_S
        queue: deque[tuple[Path, int]] = deque([(root, 0)])
        while queue and scanned < MAX_FILES and time.monotonic() <= deadline:
            here, depth = queue.popleft()
            try:
                entries = sorted(os.scandir(here), key=lambda e: e.name)
            except OSError:
                continue
            names: set[str] = set()
            subdirs: list[Path] = []
            files: list[os.DirEntry[str]] = []
            for entry in entries:
                names.add(entry.name)
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name.lower() not in SKIP_DIRS and depth < MAX_DEPTH:
                            subdirs.append(Path(entry.path))
                    else:
                        files.append(entry)
                except OSError:
                    continue
            hints |= _engine_hints(here, names)
            for subdir in subdirs:
                queue.append((subdir, depth + 1))
            for entry in files:
                scanned += 1
                if scanned > MAX_FILES:
                    break
                file = Path(entry.path)
                kind = classify_file(file)
                if kind:
                    try:
                        size = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        size = 0
                    add(file, kind, size)

    native_platform = host_os().value
    weights: dict[str, float] = {}
    for item in evidence:
        platform = KIND_PLATFORM[item["kind"]]
        weight = max(item["size"], 1) * (AUXILIARY_WEIGHT if item["auxiliary"] else 1.0)
        weights[platform] = weights.get(platform, 0) + weight
    total = sum(weights.values())
    candidates = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    has_native_game = any(
        KIND_PLATFORM[item["kind"]] == native_platform and not item["auxiliary"]
        for item in evidence
    )
    if not candidates:
        chosen, confidence = None, "none"
    elif has_native_game:
        chosen = native_platform
        share = weights.get(native_platform, 0.0) / total
        confidence = "high" if share >= 0.5 else "medium"
    else:
        chosen = candidates[0][0]
        share = candidates[0][1] / total
        confidence = "high" if share >= 0.8 else "medium" if share >= 0.5 else "low"
    evidence.sort(
        key=lambda item: (
            chosen is not None
            and KIND_PLATFORM[item["kind"]] == chosen
            and not item["auxiliary"],
            item["size"],
        ),
        reverse=True,
    )
    return {
        "path": str(root),
        "platform": chosen,
        "confidence": confidence,
        "candidates": [
            {"platform": p, "share": round(w / total, 3)} for p, w in candidates
        ],
        "evidence": evidence[:20],
        "engine_hints": sorted(hints),
        "files_scanned": scanned,
    }


def format_platform(result: dict[str, Any]) -> list[str]:
    """Format host platform or game-platform detection results."""
    if "os" in result:
        lines = [f"Host: {result['os']} {result['os_version']} ({result['arch']})"]
        for name, info in result["launchers"].items():
            lines.append(
                f"Launcher {name:9} {'yes' if info['available'] else 'no '}  {info['detail']}"
            )
        return lines
    lines = [
        f"Game platform: {result['platform'] or 'unknown'} "
        f"(confidence {result['confidence']}) in {result['path']}"
    ]
    for item in result["evidence"][:8]:
        lines.append(f"  {item['kind']:12} {item['size']:>12,}  {item['path']}")
    return lines


__all__ = [
    "classify_file",
    "detect_game",
    "format_platform",
    "host_info",
    "is_auxiliary_executable",
]
