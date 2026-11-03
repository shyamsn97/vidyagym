"""`vidyagym sandbox shell`: a builder container for any coding agent, next to the host service.

VidyaGym does not know or care which agent runs inside. It provides the container, the host
service, the skills as plain files, and a briefing in the workspace's AGENTS.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from vidyagym import __version__
from vidyagym.package.manifest import Manifest
from vidyagym.paths import home

IMAGE = f"vidyagym/builder:{__version__}"
HOME_VOLUME = "vidyagym-home"
SANDBOX_DIR = Path(__file__).resolve().parent
BEGIN = "<!-- vidyagym:begin -->"
END = "<!-- vidyagym:end -->"

BRIEFING = """\
## VidyaGym builder sandbox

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
- Run builds, installs, and `qualify` in the foreground and read their result before moving on;
  raise your shell tool's timeout rather than backgrounding them. Finish only when
  `vidyagym package check` prints `OK`: after a headless run the sandbox checks every package and
  reports the ones that aren't done.

{mode}

## Skills

Read the relevant skill file before each stage and follow it to completion. Start with
`.agents/skills/build-learning-environment/SKILL.md` for a new game, or
`.agents/skills/extend-environment/SKILL.md` when the user wants a new or changed environment
for a game that already has a `vidyagym-<id>/` package here.

{skills}
"""

HANDS_OFF = """\
## Mode: hands-off

Nobody is watching this run and nobody can answer a question. Never ask the user anything and
never end with a question or a menu of options. Make every choice yourself (route, loader,
versions, observation, actions, task, reward), write it and your reasoning in
`.vidyagym/NOTES.md`, and keep building. If a route fails, try the next one. Long build and test
loops against the live game are the job, not a reason to stop. The only things that end a run
early are an `unsupported` verdict (online-only play, anti-cheat you would have to touch, or a
protection you would have to bypass) and `ACTION NEEDED` lines from `vidyagym runtime setup`,
which only the user can do (log into Steam, start the CrossOver trial)."""

INTERACTIVE = """\
## Mode: interactive (`$VIDYAGYM_INTERACTIVE` is set)

The user is watching and wants a say in important steps. Before each of these, state what you
plan and why in two or three sentences and ask for a go-ahead:

- the integration route (mod loader, plugin, console, pixels and input), after inspection;
- changing files in the game's install directory, outside what `vidyagym install` places;
- the task and reward design, before writing `tasks.py`.

Decide everything else yourself, including small fixes, retries, and versions. Don't ask
about anything the skills already answer."""


class SandboxError(RuntimeError):
    pass


# --------------------------------------------------------------------------- workspace


def briefing(interactive: bool = False) -> str:
    from vidyagym.skill_resources import skill_description, skill_names

    skills = "\n".join(
        f"- `.agents/skills/{name}/SKILL.md`: {skill_description(name)}"
        for name in skill_names()
    )
    return BRIEFING.format(
        skills=skills, mode=INTERACTIVE if interactive else HANDS_OFF
    )


def write_agents_section(path: Path, text: str) -> None:
    """Insert or replace the VidyaGym section of an AGENTS.md, keeping everything else."""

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


def prepare_workspace(
    workspace: str | Path, *, interactive: bool = False
) -> list[Path]:
    """Install skills as plain files and write the AGENTS.md briefing; returns written paths."""

    from vidyagym.skill_resources import install_skills

    root = Path(workspace).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    written = install_skills(root, force=True)
    agents = root / "AGENTS.md"
    write_agents_section(agents, briefing(interactive))
    written.append(agents)
    claude = root / "CLAUDE.md"
    if not claude.exists():
        claude.write_text("@AGENTS.md\n", encoding="utf-8")
        written.append(claude)
    return written


# --------------------------------------------------------------------------- image


def docker() -> str:
    path = shutil.which("docker")
    if path is None:
        raise SandboxError(
            "docker not found; install Docker Desktop (macOS/Windows) or Docker Engine"
        )
    result = subprocess.run([path, "info"], capture_output=True, text=True)
    if result.returncode != 0:
        raise SandboxError("Docker is installed but not running; start Docker Desktop")
    return path


def image_tag(installs: Sequence[str] = ()) -> str:
    """The base image, or a derived one named after a hash of the extra install commands."""

    if not installs:
        return IMAGE
    digest = hashlib.sha256("\n".join(installs).encode()).hexdigest()[:8]
    return f"{IMAGE}-{digest}"


def derived_dockerfile(installs: Sequence[str]) -> str:
    runs = "\n".join(f"RUN {command}" for command in installs)
    return f"FROM {IMAGE}\nUSER root\n{runs}\nUSER builder\n"


def _image_exists(docker_path: str, tag: str) -> bool:
    return (
        subprocess.run(
            [docker_path, "image", "inspect", tag], capture_output=True
        ).returncode
        == 0
    )


def ensure_image(
    installs: Sequence[str] = (),
    *,
    rebuild: bool = False,
    echo: Callable[[str], None] = print,
) -> str:
    """Build the base image and, for `installs`, a derived image once; returns the tag."""

    docker_path = docker()
    if rebuild or not _image_exists(docker_path, IMAGE):
        echo(f"building {IMAGE} (first run takes a few minutes)...")
        result = subprocess.run([docker_path, "build", "-t", IMAGE, str(SANDBOX_DIR)])
        if result.returncode != 0:
            raise SandboxError("docker build of the base image failed (output above)")
    tag = image_tag(installs)
    if installs and (rebuild or not _image_exists(docker_path, tag)):
        echo(f"building {tag} with: {'; '.join(installs)}")
        result = subprocess.run(
            [docker_path, "build", "-t", tag, "-"],
            input=derived_dockerfile(installs),
            text=True,
        )
        if result.returncode != 0:
            raise SandboxError(
                "docker build of the --install layer failed (output above)"
            )
    return tag


def _dependencies() -> list[str]:
    """VidyaGym's own requirements (without extras), from its installed metadata."""

    from importlib.metadata import requires

    return [r for r in requires("vidyagym") or [] if "extra ==" not in r]


def stage_source() -> Path:
    """Copy this VidyaGym into a mountable source tree, whether installed from a wheel or a checkout."""

    import vidyagym

    package = Path(vidyagym.__file__).resolve().parent
    target = home() / "builder-src"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        package,
        target / "vidyagym",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (target / "pyproject.toml").write_text(
        "\n".join(
            [
                "[project]",
                'name = "vidyagym"',
                f"version = {json.dumps(__version__)}",
                'requires-python = ">=3.11"',
                f"dependencies = {json.dumps(_dependencies())}",
                "[project.scripts]",
                'vidyagym = "vidyagym.cli:main"',
                "[build-system]",
                'requires = ["hatchling"]',
                'build-backend = "hatchling.build"',
                "[tool.hatch.build.targets.wheel]",
                'packages = ["vidyagym"]',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------- run


def docker_command(
    *,
    docker_path: str,
    workspace: Path,
    source: Path,
    image: str,
    host_port: int,
    token: str,
    host_os: str,
    command: Sequence[str],
    env: Sequence[str] = (),
    tty: bool = False,
    ask_user: bool = False,
) -> list[str]:
    """The `docker run` argument list. Pure: builds arguments, runs nothing."""

    args = [
        docker_path,
        "run",
        "--rm",
        "-i",
        *(["-t"] if tty else []),
        "--name",
        f"vidyagym-sandbox-{int(time.time())}",
        "--add-host",
        "host.docker.internal:host-gateway",
        "-v",
        f"{workspace}:/workspace",
        "-v",
        f"{source}:/opt/vidyagym-src:ro",
        "-v",
        f"{HOME_VOLUME}:/home/builder",
        "-w",
        "/workspace",
        "-e",
        f"VIDYAGYM_HOST_URL=http://host.docker.internal:{host_port}",
        "-e",
        f"VIDYAGYM_HOST_TOKEN={token}",
        "-e",
        "VIDYAGYM_BRIDGE_HOST=host.docker.internal",
        "-e",
        f"VIDYAGYM_HOST_OS={host_os}",
    ]
    if ask_user:
        args += ["-e", "VIDYAGYM_INTERACTIVE=1"]
    for name in env:
        args += ["-e", name]
    return args + [image, *command]


def package_status(manifests: Iterable[Manifest]) -> tuple[list[str], bool]:
    """`vidyagym package check` for each package: one line each, and whether all pass."""

    from vidyagym.package.check import check_package

    lines, done = [], True
    for manifest in manifests:
        failed = [c.name for c in check_package(manifest.root).failed()]
        done = done and not failed
        verdict = "OK" if not failed else "NOT OK (" + ", ".join(failed) + ")"
        lines.append(f"[vidyagym] package check {manifest.root}: {verdict}")
    return lines, done


def run_sandbox(
    workspace: str | Path,
    *,
    command: str | None = None,
    installs: Sequence[str] = (),
    env: Sequence[str] = (),
    approve: str | None = None,
    rebuild: bool = False,
    ask_user: bool = False,
    echo: Callable[[str], None] = print,
) -> int:
    """Open the sandbox: interactive bash, or run `command` headless. Returns its exit code.

    The agent works hands-off unless `ask_user`, which lets it ask before important steps.
    """

    from vidyagym.host import HostServer, auto_approve, prompt_approve
    from vidyagym.launch.launchers import host_os

    interactive = command is None
    if approve is None:
        approve = "auto"
    if approve == "prompt" and interactive:
        raise SandboxError(
            "--approve prompt needs the terminal, which an interactive sandbox uses; "
            "use it with --command, or review launches in .vidyagym/host.log"
        )
    root = Path(workspace).expanduser().resolve()
    prepare_workspace(root, interactive=ask_user)
    for name in env:
        if name not in os.environ:
            echo(f"warning: --env {name} is not set on the host; it will be empty")
    image = ensure_image(installs, rebuild=rebuild, echo=echo)

    log_dir = root / ".vidyagym"
    log_dir.mkdir(parents=True, exist_ok=True)
    host_log = (log_dir / "host.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        host_log.write(message + "\n")
        host_log.flush()
        if not interactive:
            echo(message)

    server = HostServer(
        root, approve=auto_approve if approve == "auto" else prompt_approve, log=log
    ).start()
    log(f"[vidyagym host] serving {root} on {server.url} (approve={approve})")
    args = docker_command(
        docker_path=docker(),
        workspace=root,
        source=stage_source(),
        image=image,
        host_port=server.port,
        token=server.token,
        host_os=host_os().value,
        command=["bash"] if interactive else ["bash", "-lc", command],
        env=env,
        tty=interactive and sys.stdin.isatty(),
        ask_user=ask_user,
    )
    try:
        if interactive:
            return subprocess.call(args)
        runs = log_dir / "runs"
        runs.mkdir(exist_ok=True)
        transcript = runs / f"{time.strftime('%Y%m%d-%H%M%S')}.log"
        echo(f"output: {transcript}")
        with transcript.open("w", encoding="utf-8") as out:
            process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert process.stdout is not None
            for line in process.stdout:
                out.write(line)
                out.flush()
                echo(line.rstrip("\n"))
            code = process.wait()
            lines, done = package_status(server.packages().values())
            for line in lines:
                out.write(line + "\n")
                echo(line)
            return code or (0 if done else 1)
    finally:
        server.stop()
        host_log.close()
