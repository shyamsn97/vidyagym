"""Core abstractions for pluggable coding-agent harnesses and versioned skill bundles."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from vidyagym._version import __version__
from vidyagym.vendor import universal_modder

BEGIN = "<!-- vidyagym:begin -->"
END = "<!-- vidyagym:end -->"
MANIFEST_FILE = ".vidyagym.json"

BRIEFING = """\
## VidyaGym builder workspace

This workspace is used to build VidyaGym learning environments: registered Gymnasium
environments for games the user owns, usable through `vidyagym.make("<game>/<task>")`.

When you run inside the builder sandbox (`$VIDYAGYM_IN_SANDBOX` is set):

- You are in a Linux Docker container. `/workspace` is the only host directory you can see;
  everything you build goes there.
- Games run on the host machine, never in this container. Run `vidyagym platform --json` to
  learn the host OS and available launchers, and `vidyagym platform --game <id> --json` to
  detect what platform a game's binaries are for. Do not guess either.
- Find and inspect games with `vidyagym games list` and `vidyagym games scan "<Game>"`, and
  scaffold with `vidyagym new <id> --game "<Game>"`.
- Reach games only through `vidyagym host ...` (packages, methods, game-dirs, ls, launch, stop,
  status, logs, install-mod), `vidyagym install`, `vidyagym run`, `vidyagym bridge check`,
  `vidyagym qualify`, and `vidyagym.make()`. They go through the host service, which only acts
  on packages declared by a `vidyagym.yaml` in `/workspace`. Never start the game, Steam or Wine
  yourself: `vidyagym host launch <id> [--via <method>] [-- <game args>]` does it.
- Bridge ports on the host are reachable as `host.docker.internal` (`VIDYAGYM_BRIDGE_HOST` is
  set), so `vidyagym.make`, `bridge check`, and `qualify` work from here.
- Keep local exploration and build scratchpads in `notes/` at the workspace root (never inside
  `vidyagym-<id>/`, which is the clean deliverable package).
- Run builds, installs, and `qualify` in the foreground and read their result before moving on;
  raise your shell tool's timeout rather than backgrounding them. In a single-shot run, finish
  when `vidyagym package check` prints `OK`; in a `--staged` pipeline run, follow the current
  stage's scope (for example, stop after install + offline tests + smoke check in `build` rather
  than running full `qualify` prematurely).
- **Never edit VidyaGym itself.** Only edit files inside the workspace / package directory. If
  you hit a bug in VidyaGym, record it under `## VidyaGym issues` in `notes/NOTES.md` and
  report it; VidyaGym checks its own files after every build and fails runs that modify it.
- **Circuit breaker:** if the same failure repeats 3 times, stop retrying the same thing. Write
  down what you know in `notes/NOTES.md`, then change approach or stop and report it.
- **Anti-stall & verbatim launch logs:** never write multi-minute `sleep` loops (never sleep >30s
  in a single command). When diagnosing a game launch, never `grep -v` away `dlopen`/`error`/`failed`
  or truncate log lines with `cut` — always inspect `vidyagym host logs <instance> --lines 40`
  verbatim. If log line count does not grow for 20–30s and CPU is `<5%` with a blank window, treat
  the process as hung immediately and stop it with `vidyagym host stop --all`.

{mode}

## Skills

Read the relevant skill file before each stage and follow it to completion. Start with
`{skill_dir}/build-learning-environment/SKILL.md` for a new game, or
`{skill_dir}/extend-environment/SKILL.md` when the user wants a new or changed environment
for a game that already has a `vidyagym-<id>/` package here.

{skills}
"""

HANDS_OFF = """\
## Mode: hands-off

Nobody is watching this run and nobody can answer a question. Never ask the user anything and
never end with a question or a menu of options. Make every choice yourself (route, loader,
versions, observation, actions, task, reward), write it and your reasoning in
`notes/NOTES.md`, and keep building. If a launch fails, inspect its log and use at most one
materially different launch method; never repeat an identical attempt, and never retry after
`STOP_FAILED` or `REBOOT_REQUIRED`. Long build and test loops against a cleanly launched game
are the job, not a reason to stop. The only other things that end a run
early are an `unsupported` verdict (online-only play, anti-cheat you would have to touch, or a
protection you would have to bypass) and `ACTION NEEDED` lines from `vidyagym runtime setup`,
which only the user can do (install or log into Steam)."""

INTERACTIVE = """\
## Mode: interactive (`$VIDYAGYM_INTERACTIVE` is set)

The user is watching and wants a say in important steps. Search for the game automatically first
(`vidyagym games search "<Game>"` / `vidyagym games scan "<Game>"`); only ask the user where the
game is if automatic search finds nothing (for example, a custom external folder) or finds
multiple distinct installs/profiles to choose between. Before each of these, state what you plan
and why in two or three sentences and ask for a go-ahead:

- the game install/profile, only when automatic search found multiple distinct installs or none;
- the integration route (mod loader, plugin, console, pixels and input), after inspection;
- changing files in the game's install directory, outside what `vidyagym install` places;
- the task and reward design, before writing `tasks.py`.

Decide everything else yourself, including small fixes, retries, and versions. Don't ask
about anything the skills already answer."""


@dataclass(frozen=True)
class SkillSpec:
    """One skill directory packaged with VidyaGym or its vendored tooling."""

    name: str
    source: Path
    description: str
    origin: Literal["vidyagym", "universal-modder"]


@dataclass(frozen=True)
class SkillBundle:
    """Versioned set of skills installed into an agent harness's skill directory."""

    vidyagym_version: str
    vendor_revision: str
    skills: tuple[SkillSpec, ...]

    def manifest(self) -> dict[str, Any]:
        return {
            "vidyagym": self.vidyagym_version,
            "skills": [skill.name for skill in self.skills],
            "vendor_revision": self.vendor_revision,
        }

    def is_stale(self, target_dir: Path) -> bool:
        manifest_path = target_dir / MANIFEST_FILE
        if not manifest_path.is_file():
            return True
        try:
            current = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        return current != self.manifest()

    def sync(self, target_dir: Path, *, force: bool = False) -> list[Path]:
        """Install or refresh skills in `target_dir`. Refreshes automatically when stale."""

        target_dir.mkdir(parents=True, exist_ok=True)
        stale = self.is_stale(target_dir)
        overwrite = force or stale
        for skill in self.skills:
            target = target_dir / skill.name
            if target.exists() and not overwrite:
                raise FileExistsError(
                    f"skill already exists: {target}; rerun with --force to update it"
                )
        installed: list[Path] = []
        for skill in self.skills:
            target = target_dir / skill.name
            shutil.copytree(skill.source, target, dirs_exist_ok=overwrite)
            installed.append(target)
        (target_dir / MANIFEST_FILE).write_text(
            json.dumps(self.manifest(), indent=2) + "\n", encoding="utf-8"
        )
        return installed


@dataclass(frozen=True)
class RunSpec:
    """Everything a harness needs to construct an invocation command."""

    workspace: Path
    prompt: str | None = None
    interactive: bool = True
    env: Mapping[str, str] = field(default_factory=dict)
    max_budget_usd: float | None = None
    resume_session_id: str | None = None


class AgentHarness(Protocol):
    """One coding-agent runtime (Claude Code, Codex, Pi, Cursor, ...)."""

    name: str
    binary: str | None
    project_skill_dir: str
    global_skill_dir: str
    supports_resume: bool

    def available(self) -> bool: ...

    def install_skills(
        self,
        bundle: SkillBundle,
        *,
        project: Path | None = None,
        global_: bool = False,
        force: bool = False,
    ) -> list[Path]: ...

    def prepare_workspace(
        self,
        workspace: Path,
        bundle: SkillBundle,
        *,
        interactive: bool = False,
    ) -> list[Path]: ...

    def command(self, spec: RunSpec) -> list[str]: ...


def _read_description(skill_dir: Path) -> str:
    for line in (skill_dir / "SKILL.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("description:"):
            return line.removeprefix("description:").strip()
    return ""


def _discover_skills(
    root: Path, origin: Literal["vidyagym", "universal-modder"]
) -> list[SkillSpec]:
    if not root.is_dir():
        return []
    return [
        SkillSpec(
            name=path.name,
            source=path,
            description=_read_description(path),
            origin=origin,
        )
        for path in sorted(root.iterdir())
        if path.is_dir() and (path / "SKILL.md").is_file()
    ]


def default_skill_bundle(*, include_vendor: bool = True) -> SkillBundle:
    """First-party VidyaGym skills, optionally combined with curated vendored um skills."""

    first_party = _discover_skills(
        Path(__file__).resolve().parents[1] / "skills", "vidyagym"
    )
    if include_vendor:
        seen = {skill.name for skill in first_party}
        vendor = [
            skill
            for skill in _discover_skills(universal_modder.SKILLS, "universal-modder")
            if skill.name not in seen
        ]
    else:
        vendor = []
    return SkillBundle(
        vidyagym_version=__version__,
        vendor_revision=universal_modder.REVISION,
        skills=tuple(first_party + vendor),
    )


def briefing(
    bundle: SkillBundle | None = None,
    *,
    interactive: bool = False,
    skill_dir: str = ".agents/skills",
) -> str:
    active = bundle or default_skill_bundle(include_vendor=False)
    lines = "\n".join(
        f"- `{skill_dir}/{skill.name}/SKILL.md`: {skill.description}"
        for skill in active.skills
    )
    return BRIEFING.format(
        skill_dir=skill_dir,
        skills=lines,
        mode=INTERACTIVE if interactive else HANDS_OFF,
    )


def write_agents_section(path: Path, text: str) -> None:
    """Insert or replace the managed VidyaGym section of an AGENTS.md file."""

    section = f"{BEGIN}\n{text.rstrip()}\n{END}\n"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if BEGIN in existing and END in existing:
        before, _, rest = existing.partition(BEGIN)
        _, _, after = rest.partition(END)
        updated = before + section + after.lstrip("\n")
    elif existing:
        updated = existing.rstrip("\n") + "\n\n" + section
    else:
        updated = section
    path.write_text(updated, encoding="utf-8")


class BaseHarness:
    """Default implementation of `AgentHarness`; subclasses override only what differs."""

    name: str = "generic"
    binary: str | None = None
    project_skill_dir: str = ".agents/skills"
    global_skill_dir: str = "~/.agents/skills"
    supports_resume: bool = False
    supports_resume: bool = False

    def available(self) -> bool:
        return bool(self.binary and shutil.which(self.binary))

    def target_dir(self, *, project: Path | None = None, global_: bool = False) -> Path:
        if global_:
            return Path(self.global_skill_dir).expanduser().resolve()
        root = Path(project or ".").expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"project is not a directory: {root}")
        return root / self.project_skill_dir

    def install_skills(
        self,
        bundle: SkillBundle,
        *,
        project: Path | None = None,
        global_: bool = False,
        force: bool = False,
    ) -> list[Path]:
        target = self.target_dir(project=project, global_=global_)
        return bundle.sync(target, force=force)

    def prepare_workspace(
        self,
        workspace: Path,
        bundle: SkillBundle,
        *,
        interactive: bool = False,
    ) -> list[Path]:
        root = Path(workspace).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        written = self.install_skills(bundle, project=root, force=True)
        agents = root / "AGENTS.md"
        write_agents_section(
            agents,
            briefing(bundle, interactive=interactive, skill_dir=self.project_skill_dir),
        )
        written.append(agents)
        return written

    def command(self, spec: RunSpec) -> list[str]:
        raise RuntimeError(
            f"harness {self.name!r} does not have a standalone CLI launcher"
        )
