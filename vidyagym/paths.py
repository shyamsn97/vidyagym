"""Per-user VidyaGym state directory."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """`$VIDYAGYM_HOME` or `~/.vidyagym`."""

    root = Path(os.environ.get("VIDYAGYM_HOME", "~/.vidyagym")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def installs_dir() -> Path:
    path = home() / "installs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def games_dir() -> Path:
    path = home() / "games"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = home() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bin_dir() -> Path:
    path = home() / "bin"
    path.mkdir(parents=True, exist_ok=True)
    return path


def steam_dir() -> Path:
    path = home() / "steam"
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        path.chmod(0o700)
    return path
