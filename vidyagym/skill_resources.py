"""Locate and install the first-party skills shipped with the VidyaGym wheel."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from vidyagym import __version__
from vidyagym.vendor import universal_modder

# `.agents/skills` is the cross-tool location; `.claude/skills` is where Claude Code looks.
SKILL_DIRS = (".agents/skills", ".claude/skills")


def skills_root() -> Path:
    return Path(__file__).resolve().with_name("skills")


def skill_names() -> tuple[str, ...]:
    return tuple(
        path.name
        for path in sorted(skills_root().iterdir())
        if (path / "SKILL.md").is_file()
    )


def skill_description(name: str) -> str:
    """The `description:` line from a skill's front matter."""

    for line in (
        (skills_root() / name / "SKILL.md").read_text(encoding="utf-8").splitlines()
    ):
        if line.startswith("description:"):
            return line.removeprefix("description:").strip()
    return ""


def vendor_resources_root() -> Path:
    return universal_modder.ROOT


def install_skills(project: str | Path = ".", *, force: bool = False) -> list[Path]:
    """Copy the skills as plain files into every directory in SKILL_DIRS; returns the targets."""

    root = Path(project).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"project is not a directory: {root}")
    installed = []
    for skill_dir in SKILL_DIRS:
        target_root = root / skill_dir
        target_root.mkdir(parents=True, exist_ok=True)
        for name in skill_names():
            target = target_root / name
            if target.exists() and not force:
                raise FileExistsError(
                    f"skill already exists: {target}; rerun with --force to update it"
                )
        for name in skill_names():
            target = target_root / name
            shutil.copytree(skills_root() / name, target, dirs_exist_ok=force)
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
