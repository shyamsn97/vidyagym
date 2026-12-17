"""Read-only, deterministic fingerprints for games, package sources, and artifacts."""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from vidyagym._version import __version__
from vidyagym.integrity import canonical_sha256, sha256_file
from vidyagym.schemas import (
    ArtifactFingerprint,
    FileFingerprint,
    GameFingerprint,
    SourceFingerprint,
)

from .manifest import MANIFEST_NAME, load_manifest

VENDOR_VERSION = "none"
VENDOR_REVISION = "none"

if TYPE_CHECKING:
    from .manifest import Manifest


BUILD_INPUTS = {
    "Cargo.toml",
    "CMakeLists.txt",
    "Directory.Build.props",
    "Directory.Build.targets",
    "Gemfile",
    "Makefile",
    "build.gradle",
    "build.gradle.kts",
    "go.mod",
    "gradle.properties",
    "package.json",
    "pom.xml",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "settings.gradle",
    "settings.gradle.kts",
    "tox.ini",
}
LOCK_INPUTS = {
    "Cargo.lock",
    "Gemfile.lock",
    "go.sum",
    "gradle.lockfile",
    "package-lock.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "yarn.lock",
}
IGNORED_PARTS = {
    # Tool caches and game run directories (as in `package check`): never authored inputs, and
    # rewritten by every build or launch.
    ".deps",
    ".gradle",
    ".vidyagym",
    "logs",
    "run",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "bin",
    "build",
    "dist",
    "evidence",
    "node_modules",
    "obj",
    "out",
}


def _gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return []
    patterns: list[str] = []
    for raw in gitignore.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        patterns.append(line.rstrip("/"))
    return patterns


def _matches_gitignore(relative: Path, patterns: list[str]) -> bool:
    if not patterns:
        return False
    import fnmatch

    posix = relative.as_posix()
    for pat in patterns:
        if "/" in pat:
            trimmed = pat.lstrip("/")
            if fnmatch.fnmatch(posix, trimmed) or posix.startswith(trimmed + "/"):
                return True
        else:
            if any(fnmatch.fnmatch(part, pat) for part in relative.parts):
                return True
    return False


def _logical_file(path: Path, root: Path) -> FileFingerprint:
    return FileFingerprint(
        path=path.relative_to(root).as_posix(),
        sha256=sha256_file(path),
        size=path.stat().st_size,
    )


def _source_inputs(root: Path) -> list[Path]:
    """Select authored inputs, excluding outputs, docs, caches, and machine-local evidence."""

    selected: set[Path] = set()
    manifest = root / MANIFEST_NAME
    if manifest.is_file():
        selected.add(manifest)
    ignored_patterns = _gitignore_patterns(root)
    for path in root.rglob("*"):
        if (
            not path.is_file()
            or path.is_symlink()
            or any(part in IGNORED_PARTS for part in path.relative_to(root).parts)
        ):
            continue
        relative = path.relative_to(root)
        if relative.parts[:1] == ("bridge",) and (
            path.suffix.lower() in {".md", ".log", ".tmp"}
            or _matches_gitignore(relative, ignored_patterns)
        ):
            continue
        if (
            path.suffix == ".py"
            or relative.parts[:1] == ("bridge",)
            or path.name in BUILD_INPUTS
            or path.name in LOCK_INPUTS
            or path.suffix == ".lock"
            or path.name.startswith("requirements")
            or path.name.endswith((".csproj", ".fsproj", ".sln"))
        ):
            selected.add(path)
    return sorted(selected, key=lambda path: path.relative_to(root).as_posix())


def source_fingerprint(root: str | Path) -> SourceFingerprint:
    """Fingerprint build inputs without including the checkout's absolute path."""

    root = Path(root).expanduser().resolve()
    files = tuple(_logical_file(path, root) for path in _source_inputs(root))
    versions = {
        "vidyagym": __version__,
        "vendor_version": VENDOR_VERSION,
        "vendor_revision": VENDOR_REVISION,
    }
    sha256 = canonical_sha256(
        {
            "files": [
                {"path": item.path, "sha256": item.sha256, "size": item.size}
                for item in files
            ],
            "versions": versions,
        }
    )
    return SourceFingerprint(
        sha256=sha256,
        files=files,
        vidyagym_version=__version__,
        vendor_version=VENDOR_VERSION,
        vendor_revision=VENDOR_REVISION,
    )


def artifact_fingerprints(
    manifest_or_root: "Manifest | str | Path",
) -> tuple[ArtifactFingerprint, ...]:
    """Fingerprint existing files selected by a manifest's install rules."""

    manifest = (
        manifest_or_root
        if not isinstance(manifest_or_root, (str, Path))
        else load_manifest(manifest_or_root)
    )
    from vidyagym.runtime.launch.launchers import host_os

    current_os = host_os()
    found: set[Path] = set()
    for step in manifest.install or ():
        if not step.applies_to(current_os):
            continue
        pattern = str(manifest.root / step.from_)
        found.update(
            path.resolve()
            for name in glob.glob(pattern, recursive=True)
            if (path := Path(name)).is_file()
        )
    return tuple(
        ArtifactFingerprint(**_logical_file(path, manifest.root).model_dump())
        for path in sorted(found, key=lambda item: item.relative_to(manifest.root).as_posix())
    )


def _steam_build_id(game_dir: Path, app_id: int | None) -> str | None:
    if app_id is None:
        return None
    candidates = [
        game_dir.parent.parent / f"appmanifest_{app_id}.acf",
        game_dir / f"appmanifest_{app_id}.acf",
    ]
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = re.search(r'"buildid"\s+"([^"]+)"', text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _managed_files(game_dir: Path) -> Iterable[Path]:
    patterns = (
        "*_Data/Managed/Assembly-CSharp.dll",
        "*_Data/Managed/Assembly-CSharp-firstpass.dll",
        "Managed/Assembly-CSharp.dll",
    )
    found: set[Path] = set()
    for pattern in patterns:
        found.update(path for path in game_dir.glob(pattern) if path.is_file())
    return sorted(found, key=lambda path: path.relative_to(game_dir).as_posix())


def game_fingerprint(
    game_dir: str | Path,
    *,
    platform: str | None = None,
    steam_app: int | None = None,
    executable: str | Path | None = None,
) -> GameFingerprint:
    """Fingerprint an installed game using only deterministic signals that are available."""

    from vidyagym.runtime.launch.detect import detect_game

    root = Path(game_dir).expanduser().resolve()
    detection = detect_game(root)
    selected_platform = platform or detection.get("platform") or "any"
    executable_path: Path | None = None
    if executable is not None:
        candidate = Path(executable)
        executable_path = candidate if candidate.is_absolute() else root / candidate
        if executable_path.is_file():
            resolved = executable_path.resolve()
            executable_path = resolved if resolved.is_relative_to(root) else None
    elif detection.get("evidence"):
        candidate = detection["evidence"][0]["path"]
        executable_path = root / candidate
    executable_file = (
        _logical_file(executable_path, root)
        if executable_path is not None and executable_path.is_file()
        else None
    )
    assemblies = tuple(_logical_file(path, root) for path in _managed_files(root))
    build_id = _steam_build_id(root, steam_app)
    signals = {
        "platform": str(selected_platform),
        "steam_app": steam_app,
        "steam_build_id": build_id,
        "executable": executable_file.model_dump() if executable_file else None,
        "managed_assemblies": [item.model_dump() for item in assemblies],
    }
    return GameFingerprint(
        sha256=canonical_sha256(signals),
        platform=str(selected_platform),
        steam_app=steam_app,
        steam_build_id=build_id,
        executable=executable_file,
        managed_assemblies=assemblies,
    )


def manifest_game_fingerprint(
    manifest_or_root: "Manifest | str | Path",
    *,
    game_dir: str | Path | None = None,
) -> GameFingerprint:
    """Fingerprint the game selected by a manifest."""

    manifest = (
        manifest_or_root
        if not isinstance(manifest_or_root, (str, Path))
        else load_manifest(manifest_or_root)
    )
    root = Path(game_dir).expanduser().resolve() if game_dir else manifest.find_game_dir()
    if root is None:
        raise FileNotFoundError("none of the manifest's game_dir candidates exists")
    executable = None
    if manifest.launch:
        for part in manifest.launch:
            expanded = part.replace("{game_dir}", str(root))
            candidate = Path(expanded)
            if candidate.is_file():
                resolved = candidate.resolve()
                if resolved.is_relative_to(root):
                    executable = resolved
                    break
    return game_fingerprint(
        root,
        platform=manifest.platform.value,
        steam_app=manifest.steam_app,
        executable=executable,
    )


__all__ = [
    "artifact_fingerprints",
    "game_fingerprint",
    "manifest_game_fingerprint",
    "source_fingerprint",
]
