"""Locate and install the skills shipped with the VidyaGym wheel."""

from __future__ import annotations

from pathlib import Path

from vidyagym.builder.harnesses import (
    default_skill_bundle,
    resolve_harnesses,
)
from vidyagym.vendor import universal_modder

# Kept for callers/tests inspecting the default cross-tool skill directories.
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


def install_skills(
    project: str | Path = ".",
    *,
    force: bool = False,
    harness: str | None = None,
    global_: bool = False,
    include_vendor: bool = True,
) -> list[Path]:
    """Install versioned skills for one harness or the default multi-agent set."""

    bundle = default_skill_bundle(include_vendor=include_vendor)
    if harness is None:
        harnesses = [h for h in resolve_harnesses("all") if h.name in {"claude", "codex"}]
    else:
        harnesses = resolve_harnesses(harness)
    project_path = None if global_ else Path(project).expanduser().resolve()
    installed: list[Path] = []
    seen_targets: set[Path] = set()
    for item in harnesses:
        target = item.target_dir(project=project_path, global_=global_)
        if target in seen_targets:
            continue
        seen_targets.add(target)
        installed.extend(
            item.install_skills(
                bundle, project=project_path, global_=global_, force=force
            )
        )
    return installed
