"""`vidyagym init`: install the build and collection skills in a workspace."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

WORKSPACE_GITIGNORE = """# VidyaGym workspace hygiene (keep retail game data & scratch out of git)
.game_data/
notes/
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.DS_Store
*.vpk
*.pak
*.wad
*.iso
*.rom
*.tmp
"""

WORKSPACE_NOTES = """# VidyaGym workspace

## Design contract — before coding
- Full default objective, optional `verify_options`, native wins/losses and blocking requirements:
- Engine, reset/seed hooks, controls, preconditions, observable effects and POVs:
- Bridge state/events, rewards by phase, teacher strategy and aim bounds:
- Measurable targets per profile, development cases and separate held-out seeds:
- Optimization cutoff, job deadline or trial limit, measured cost per attempt:

## Development
- Attached preflight: reset overrides, frames, controls, timing, unresolved defects:
- Every trial: revision, settings, seed, outcome, progress, return, failure, motion, duration:
- Best matching checkpoint, evidence, selection rationale:

## Delivery
- Held-out wins/attempts: full default, short profile and configured variants separately:
- Cold verify verdict per task, report, recorded attempt/seed/step range and visual findings:
- Throughput (`reset_ms`, `step_hz`, `capture_ms`), limitations and unmet targets:
"""


def bundled_skill_dir(name: str = "vidyagym") -> Path:
    """Locate a bundled skill inside the installed package (or repo root)."""
    pkg_skill = Path(__file__).resolve().parents[1] / "skills" / name
    if (pkg_skill / "SKILL.md").is_file():
        return pkg_skill
    repo_skill = Path(__file__).resolve().parents[2] / ".agents" / "skills" / name
    if (repo_skill / "SKILL.md").is_file():
        return repo_skill
    raise FileNotFoundError(
        f"Bundled VidyaGym skill not found at {pkg_skill} or {repo_skill}"
    )


def init_workspace(
    directory: str | Path = ".",
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Install both skills for agent clients, plus `.gitignore` and `NOTES.md`."""
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    sources = [bundled_skill_dir(name) for name in ("vidyagym", "vidyagym-collect")]

    installed_skills: list[str] = []
    for skill_src in sources:
        for client in (".agents", ".claude"):
            dst = root / client / "skills" / skill_src.name
            if dst.resolve() != skill_src.resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(skill_src, dst)
            installed_skills.append(str(dst))

    created: list[str] = []
    gitignore = root / ".gitignore"
    if force or not gitignore.exists():
        gitignore.write_text(WORKSPACE_GITIGNORE, encoding="utf-8")
        created.append(str(gitignore))

    notes = root / "NOTES.md"
    if force or not notes.exists():
        notes.write_text(WORKSPACE_NOTES, encoding="utf-8")
        created.append(str(notes))

    return {
        "root": str(root),
        "skill_source": str(sources[0]),
        "skills": installed_skills,
        "created": created,
    }


__all__ = ["bundled_skill_dir", "init_workspace"]
