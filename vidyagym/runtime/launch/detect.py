"""Detect the host platform and what platform a game's binaries are built for.

Game detection reads file headers (magic bytes), never trusting names alone.
"""

from __future__ import annotations

import os
import platform as _platform
from pathlib import Path
from typing import Any

from vidyagym.runtime.launch.launchers import LAUNCHERS, host_os

MAX_DEPTH = 6
MAX_FILES = 20000
SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "logs",
    "crash-reports",
    "screenshots",
}
LIBRARY_SUFFIXES = {".dll", ".dylib", ".jnilib", ".so", ".bundle", ".node"}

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
    if suffix in LIBRARY_SUFFIXES:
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
# Store/launcher apps often sit next to the game; they count for a tenth of their size.
LAUNCHER_WEIGHT = 0.1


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
        evidence.append(
            {"path": relative, "kind": kind, "size": size, "launcher": launcher}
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
        for current, dirs, files in os.walk(root):
            here = Path(current)
            depth = len(here.relative_to(root).parts)
            names = set(files) | set(dirs)
            hints |= _engine_hints(here, names)
            dirs[:] = [
                d for d in sorted(dirs) if d not in SKIP_DIRS and depth < MAX_DEPTH
            ]
            for name in sorted(files):
                scanned += 1
                if scanned > MAX_FILES:
                    break
                file = here / name
                if file.is_symlink():
                    continue
                kind = classify_file(file)
                if kind:
                    add(file, kind, size_of(file))
            if scanned > MAX_FILES:
                break

    weights: dict[str, float] = {}
    for item in evidence:
        platform = KIND_PLATFORM[item["kind"]]
        weight = max(item["size"], 1) * (LAUNCHER_WEIGHT if item["launcher"] else 1)
        weights[platform] = weights.get(platform, 0) + weight
    total = sum(weights.values())
    candidates = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    if not candidates:
        chosen, confidence = None, "none"
    else:
        chosen = candidates[0][0]
        share = candidates[0][1] / total
        confidence = "high" if share >= 0.8 else "medium" if share >= 0.5 else "low"
    evidence.sort(key=lambda item: item["size"], reverse=True)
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


__all__ = ["classify_file", "detect_game", "format_platform", "host_info"]
