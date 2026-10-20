"""VidyaGym command-line interface."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Annotated

import typer

from vidyagym import __version__, make
from vidyagym.qualification import qualify as qualify_adapter
from vidyagym.registry import descriptors
from vidyagym.skill_resources import (
    install_claude_code,
    skill_names,
    skills_root,
    vendor_resources_root,
)

app = typer.Typer(
    name="vidyagym",
    help="Build, qualify, and run learning environments for games you own.",
    no_args_is_help=True,
)
adapters_app = typer.Typer(help="Discover installed adapter plugins.")
app.add_typer(adapters_app, name="adapters")
skills_app = typer.Typer(
    help="Inspect and install VidyaGym's first-party agent skills."
)
app.add_typer(skills_app, name="skills")
DEFAULT_PROJECT = Path(".")


def _dump(value) -> str:
    return json.dumps(value, indent=2, default=str)


@app.command()
def doctor(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.")
    ] = False,
) -> None:
    """Report whether the core package is ready."""

    result = {
        "vidyagym": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "adapters": [descriptor.id for descriptor in descriptors()],
        "ok": sys.version_info >= (3, 11),
    }
    if as_json:
        typer.echo(_dump(result))
    else:
        typer.echo(f"VidyaGym {result['vidyagym']}")
        typer.echo(f"Python {result['python']} on {result['platform']}")
        typer.echo(f"Adapters: {', '.join(result['adapters']) or '(none)'}")
        typer.echo("PASS" if result["ok"] else "FAIL")
    if not result["ok"]:
        raise typer.Exit(1)


@adapters_app.command("list")
def adapters_list(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.")
    ] = False,
) -> None:
    """List built-in and entry-point adapter plugins without launching games."""

    values = [descriptor.model_dump(mode="json") for descriptor in descriptors()]
    if as_json:
        typer.echo(_dump(values))
        return
    for descriptor in descriptors():
        tasks = ", ".join(descriptor.tasks)
        typer.echo(
            f"{descriptor.id} {descriptor.version} — {descriptor.display_name} [{tasks}]"
        )


@skills_app.command("list")
def skills_list() -> None:
    """List the first-party skills shipped with this VidyaGym version."""

    for name in skill_names():
        typer.echo(name)


@skills_app.command("path")
def skills_path(
    vendor: Annotated[
        bool,
        typer.Option(
            "--vendor", help="Print the curated universal-modder resource path."
        ),
    ] = False,
) -> None:
    """Print the packaged skill or vendored resource directory."""

    typer.echo(vendor_resources_root() if vendor else skills_root())


@skills_app.command("install")
def skills_install(
    project: Annotated[
        Path,
        typer.Option(
            "--project",
            file_okay=False,
            resolve_path=True,
            help="Project in which to install .claude/skills.",
        ),
    ] = DEFAULT_PROJECT,
    force: Annotated[
        bool,
        typer.Option("--force", help="Update skills previously installed by VidyaGym."),
    ] = False,
) -> None:
    """Install project-scoped Claude Code skills."""

    try:
        installed = install_claude_code(project, force=force)
    except (ValueError, FileExistsError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc
    for path in installed:
        typer.echo(path)


@app.command("run")
def run_environment(
    environment: Annotated[str, typer.Argument(help="Adapter or adapter/task id.")],
    episodes: Annotated[int, typer.Option(min=1)] = 1,
    max_steps: Annotated[int, typer.Option(min=1)] = 100,
) -> None:
    """Run random legal actions for a smoke test."""

    env = make(environment)
    try:
        for episode in range(episodes):
            _, info = env.reset(seed=episode)
            total = 0.0
            terminated = truncated = False
            steps = 0
            while not (terminated or truncated) and steps < max_steps:
                _, reward, terminated, truncated, info = env.step(
                    env.action_space.sample()
                )
                total += reward
                steps += 1
            typer.echo(
                f"episode={episode} steps={steps} return={total:.6g} "
                f"terminated={terminated} truncated={truncated} tick={info.get('tick')}"
            )
    finally:
        env.close()


@app.command("qualify")
def qualify(
    environment: Annotated[str, typer.Argument(help="Adapter or adapter/task id.")],
    fault: Annotated[
        str | None,
        typer.Option(help="Inject a built-in dummy fault for qualification testing."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.")
    ] = False,
) -> None:
    """Run core API, determinism, reset, reward, and failure checks."""

    options = {"fault": fault} if fault else {}
    report = qualify_adapter(environment, options=options)
    if as_json:
        typer.echo(_dump(report.model_dump(mode="json")))
    else:
        for check in report.checks:
            detail = f": {check.detail}" if check.detail else ""
            typer.echo(f"{check.status.value.upper():7} {check.name}{detail}")
        typer.echo("QUALIFIED" if report.passed else "FAILED")
    if not report.passed:
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
