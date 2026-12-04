"""Root command wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.bridge import bridge_app
from vidyagym.cli.build import (
    attach_bundle, build_environment, detach_bundle, docs, games_app, harnesses, init_workspace,
    inspect_bundle, install, new_package, package_app, skills_app, uninstall, universal_modder,
)
from vidyagym.cli.common import JsonFlag, dump, emit
from vidyagym.cli.host import doctor, host_app, platform_command, runtime_app, sandbox_app
from vidyagym.cli.run import (
    play, qualify, record, run_environment, save_frames, session_app, timing_app, trace_app,
)
from vidyagym.cli.steam import steam_app
from vidyagym.cli.train import train_command, train_eval, train_status
from vidyagym.deploy.cli import app as deploy_app

app = typer.Typer(
    name="vidyagym",
    help="Build, install, qualify, and run learning environments for games you own.",
    no_args_is_help=True,
)
adapters_app = typer.Typer(help="Discover installed adapter plugins.", no_args_is_help=True)

for command, group in (
    (adapters_app, "adapters"), (session_app, "session"), (skills_app, "skills"),
    (bridge_app, "bridge"), (host_app, "host"), (package_app, "package"),
    (sandbox_app, "sandbox"), (runtime_app, "runtime"), (games_app, "games"),
    (steam_app, "steam"), (trace_app, "trace"), (timing_app, "timing"),
    (deploy_app, "deploy"),
):
    app.add_typer(command, name=group)


@adapters_app.command("list")
def adapters_list(as_json: JsonFlag = False) -> None:
    """List built-in and installed adapter plugins."""
    from vidyagym.gym.registry import descriptors

    values = descriptors()
    emit(
        [v.model_dump(mode="json") for v in values],
        (f"{v.id} {v.version}: {v.display_name} [{', '.join(v.tasks)}]" for v in values),
        as_json,
    )


def schema(output: Annotated[Path | None, typer.Option(help="Write to a file.")] = None) -> None:
    """Print the JSON Schema for vidyagym.yaml."""
    from vidyagym.package.manifest import json_schema

    text = dump(json_schema()) + "\n"
    output.write_text(text, encoding="utf-8") if output else typer.echo(text, nl=False)


for name, command in (
    ("doctor", doctor), ("schema", schema), ("run", run_environment), ("frames", save_frames),
    ("qualify", qualify), ("play", play), ("record", record), ("new", new_package),
    ("init", init_workspace), ("build", build_environment), ("harnesses", harnesses),
    ("docs", docs), ("install", install), ("uninstall", uninstall),
    ("inspect", inspect_bundle), ("attach", attach_bundle), ("detach", detach_bundle),
    ("platform", platform_command), ("train", train_command),
    ("train-status", train_status), ("train-eval", train_eval),
):
    app.command(name)(command)

trace_app.command("record")(record)
app.command(
    "um",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=False,
)(universal_modder)


def main() -> None:
    app()
