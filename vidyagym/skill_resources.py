"""Locate and install the first-party skills shipped with the VidyaGym wheel."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from vidyagym import __version__
from vidyagym.vendor import universal_modder


def skills_root() -> Path:
    return Path(__file__).resolve().with_name("skills")


def skill_names() -> tuple[str, ...]:
    return tuple(
        path.name
        for path in sorted(skills_root().iterdir())
        if (path / "SKILL.md").is_file()
    )


def vendor_resources_root() -> Path:
    return universal_modder.ROOT


def install_claude_code(
    project: str | Path = ".", *, force: bool = False
) -> list[Path]:
    """Install project-scoped Claude Code skills and return their target paths."""

    root = Path(project).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"project is not a directory: {root}")
    target_root = root / ".claude" / "skills"
    target_root.mkdir(parents=True, exist_ok=True)
    installed = []
    for name in skill_names():
        source = skills_root() / name
        target = target_root / name
        if target.exists() and not force:
            raise FileExistsError(
                f"skill already exists: {target}; rerun with --force to update it"
            )
        shutil.copytree(source, target, dirs_exist_ok=force)
        installed.append(target)
    manifest = {
        "vidyagym": __version__,
        "skills": list(skill_names()),
        "vendor_revision": universal_modder.REVISION,
    }
    (target_root / ".vidyagym.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return installed
