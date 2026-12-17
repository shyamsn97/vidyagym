"""Root command wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.bridge import bridge_app
from vidyagym.cli.common import JsonFlag, dump, emit
from vidyagym.cli.host import doctor, host_app, platform_command, runtime_app
from vidyagym.cli.package import (
    attach_bundle, detach_bundle, games_app, init_cmd, inspect_bundle, install,
    new_package, package_app, uninstall,
)
from vidyagym.cli.run import (
    forensics, play, qualify, record, run_environment, save_frames, session_app,
    trace_app, verify_package,
)
from vidyagym.cli.train import train_command, train_eval
from vidyagym.cli.wm import collect_command, wm_app
from vidyagym.deploy.cli import app as deploy_app

app = typer.Typer(
    name="vidyagym",
    help="Install, verify, record, and run real-game Gymnasium environments for games you own.",
    no_args_is_help=True,
)
adapters_app = typer.Typer(help="Discover installed adapter plugins.", no_args_is_help=True)

for command, group in (
    (adapters_app, "adapters"), (session_app, "session"),
    (bridge_app, "bridge"), (host_app, "host"), (package_app, "package"),
    (runtime_app, "runtime"), (games_app, "games"),
    (trace_app, "trace"), (deploy_app, "deploy"), (wm_app, "wm"),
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
    ("init", init_cmd), ("verify", verify_package),
    ("doctor", doctor), ("schema", schema), ("run", run_environment), ("frames", save_frames),
    ("qualify", qualify), ("forensics", forensics), ("play", play), ("record", record),
    ("new", new_package), ("install", install), ("uninstall", uninstall),
    ("inspect", inspect_bundle), ("attach", attach_bundle), ("detach", detach_bundle),
    ("platform", platform_command), ("collect", collect_command), ("train", train_command),
    ("train-eval", train_eval),
):
    app.command(name)(command)

trace_app.command("record")(record)


def main() -> None:
    app()
