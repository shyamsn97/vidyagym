"""Leave the user's game untouched: snapshot its install and settings before a launch, undo after.

Before each launch VidyaGym records every file under the protected directories (the game
directory, the game's Steam `userdata/<user>/<app>` folders, and the manifest's
`settings_dirs`) and copies the small ones aside. After the game stops it waits for the game to
finish writing, then restores changed and deleted files and removes new ones. Paths the manifest
lists in `game_writes` are left alone. Anything it can't undo (a large file it didn't back up)
is reported, and `qualify` fails on it.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from vidyagym.runtime.specs import LaunchSpec

SMALL = 1 << 20
BACKUP_LIMIT = 512 << 20
SETTLE_POLL_S = 1.0


def steam_userdata_roots(launcher: Any = None) -> list[Path]:
    """Every native Steam `userdata` folder on this machine VidyaGym knows about."""

    home = Path.home()
    if sys.platform == "darwin":
        roots = [home / "Library/Application Support/Steam/userdata"]
    elif sys.platform == "win32":
        roots = [Path(r"C:\Program Files (x86)\Steam\userdata")]
    else:
        roots = [home / ".local/share/Steam/userdata", home / ".steam/steam/userdata"]
    return roots


def protected_dirs(
    spec: LaunchSpec, game_dir: Path | None, launcher: Any = None
) -> list[Path]:
    if not isinstance(spec, LaunchSpec) and hasattr(spec, "launch_spec"):
        spec = spec.launch_spec()
    dirs = [game_dir] if game_dir else []
    if spec.steam_app is not None:
        for userdata in steam_userdata_roots(launcher):
            if userdata.is_dir():
                dirs += sorted(userdata.glob(f"*/{spec.steam_app}"))
    dirs += list(spec.settings_dirs)
    unique: list[Path] = []
    for path in dirs:
        path = path.resolve()
        if path.is_dir() and path not in unique:
            unique.append(path)
    return unique


IMMUTABLE_ASSET_SUFFIXES = {
    ".vpk", ".pak", ".uasset", ".umap", ".uexp", ".ubulk",
    ".bundle", ".assets", ".ress", ".resource", ".sharedassets",
    ".bnk", ".wem", ".bank", ".fsb",
    ".tga", ".dds", ".png", ".jpg", ".jpeg", ".bmp", ".webp",
    ".wav", ".mp3", ".ogg", ".flac",
    ".mp4", ".webm", ".bik", ".bik2",
    ".ttf", ".otf", ".woff", ".woff2",
}


def _scan(root: Path) -> tuple[dict[str, list[int]], list[str]]:
    files: dict[str, list[int]] = {}
    dirs: list[str] = []
    stack: list[tuple[Path, str]] = [(root, "")]
    while stack:
        current, rel_prefix = stack.pop()
        try:
            entries = os.scandir(current)
        except OSError:
            continue
        with entries:
            for entry in entries:
                rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir:
                    dirs.append(rel)
                    stack.append((Path(entry.path), rel))
                else:
                    try:
                        stat = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    files[rel] = [stat.st_size, stat.st_mtime_ns]
    return files, dirs


def _allowed(rel: str, patterns: list[str]) -> bool:
    return any(
        fnmatch.fnmatch(rel, p) or rel.startswith(p.rstrip("/") + "/") for p in patterns
    )


def _is_immutable_object_blob(rel: str) -> bool:
    """Content-addressed and compiled read-only asset stores (e.g. Minecraft
    `assets/objects/ab/<sha1>`, Source 2 `*_c`/`.vpk`, Unreal `.uasset`, textures/audio)
    hold tens of thousands of read-only blobs; track their size/mtime in `snapshot.json`,
    but don't burn backup budget copying them before mutable config and save files."""

    parts = rel.split("/")
    if len(parts) == 4 and parts[0] == "assets" and parts[1] == "objects":
        fanout, digest = parts[2], parts[3]
        if (
            len(fanout) == 2
            and len(digest) >= 32
            and all(c in "0123456789abcdef" for c in fanout + digest)
        ):
            return True
    suffix = Path(rel).suffix.lower()
    return suffix in IMMUTABLE_ASSET_SUFFIXES or suffix.endswith("_c")


def _processes_mention(names: list[str]) -> bool:
    if sys.platform == "win32" or not names:
        return False
    try:
        out = subprocess.run(
            ["ps", "-axo", "command"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(name in line for line in out.splitlines()[1:] for name in names)


class Guard:
    """One launch's snapshot, kept on disk so a later process can still undo it."""

    def __init__(self, path: Path, state: dict[str, Any]):
        self.path = path
        self.state = state

    @classmethod
    def take(
        cls,
        path: Path,
        roots: list[Path],
        game_dir: Path | None = None,
        game_writes: list[str] | None = None,
    ) -> "Guard":
        if path.exists():
            shutil.rmtree(path)
        backup = path / "backup"
        backup.mkdir(parents=True)
        budget = BACKUP_LIMIT
        writes = list(game_writes or [])
        resolved_game = str(game_dir.resolve()) if game_dir else None
        snapshots = []
        for index, root in enumerate(roots):
            files, dirs = _scan(root)
            allow = writes if str(root.resolve()) == resolved_game else []
            ordered = sorted(
                files.items(),
                key=lambda item: (item[0].count("/"), item[1][0], item[0]),
            )
            for rel, (size, _) in ordered:
                if (
                    size > SMALL
                    or size > budget
                    or _allowed(rel, allow)
                    or _is_immutable_object_blob(rel)
                ):
                    continue
                target = backup / str(index) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(root / rel, target, follow_symlinks=False)
                except OSError:
                    continue
                budget -= size
            snapshots.append({"root": str(root), "files": files, "dirs": dirs})
        state = {
            "taken": time.time(),
            "game_dir": resolved_game,
            "game_writes": writes,
            "roots": snapshots,
        }
        (path / "snapshot.json").write_text(json.dumps(state), encoding="utf-8")
        return cls(path, state)

    @classmethod
    def load(cls, path: Path) -> "Guard | None":
        try:
            state = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return cls(path, state)

    def _settle(self, timeout: float) -> None:
        """Wait until the game has exited and stopped writing to the protected dirs."""

        game_dir = self.state.get("game_dir")
        names = [game_dir, game_dir.replace("/", "\\")] if game_dir else []
        deadline = time.monotonic() + timeout
        while _processes_mention(names) and time.monotonic() < deadline:
            time.sleep(SETTLE_POLL_S)
        previous, quiet = None, 0
        while time.monotonic() < deadline and quiet < 2:
            current = [_scan(Path(r["root"]))[0] for r in self.state["roots"]]
            quiet = quiet + 1 if current == previous else 0
            previous = current
            if quiet < 2:
                time.sleep(SETTLE_POLL_S)

    def restore(self, settle: float = 30) -> dict[str, Any]:
        """Undo every change since the snapshot; returns what was done and what wasn't."""

        self._settle(settle)
        report: dict[str, list[str]] = {
            "restored": [],
            "removed": [],
            "allowed": [],
            "unrestorable": [],
        }
        writes = self.state["game_writes"]
        for index, snap in enumerate(self.state["roots"]):
            root = Path(snap["root"])
            before = snap["files"]
            after, after_dirs = _scan(root)
            backup = self.path / "backup" / str(index)
            allow = writes if snap["root"] == self.state.get("game_dir") else []
            for rel in sorted(set(before) | set(after)):
                if before.get(rel) == after.get(rel):
                    continue
                label = str(root / rel)
                if _allowed(rel, allow):
                    report["allowed"].append(label)
                    continue
                saved = backup / rel
                try:
                    if rel in before and saved.exists():
                        (root / rel).parent.mkdir(parents=True, exist_ok=True)
                        (root / rel).unlink(missing_ok=True)
                        shutil.copy2(saved, root / rel, follow_symlinks=False)
                        report["restored"].append(label)
                    elif rel not in before and after[rel][0] <= SMALL:
                        (root / rel).unlink()
                        report["removed"].append(label)
                    else:
                        report["unrestorable"].append(label)
                except OSError as exc:
                    report["unrestorable"].append(f"{label} ({exc})")
            known = set(snap["dirs"])
            for rel in sorted(set(after_dirs) - known, key=len, reverse=True):
                if _allowed(rel, allow):
                    continue
                try:
                    (root / rel).rmdir()
                except OSError:
                    pass
        shutil.rmtree(self.path, ignore_errors=True)
        return report


def summary(report: dict[str, Any] | None) -> str:
    if not report:
        return "no protected directories"
    parts = [f"{len(report[k])} {k}" for k in ("restored", "removed") if report[k]]
    if report["unrestorable"]:
        parts.append(
            f"{len(report['unrestorable'])} NOT undone: "
            + ", ".join(report["unrestorable"][:5])
        )
    return "game files untouched" if not parts else "game files: " + "; ".join(parts)
