"""Host, runtime, platform, and sandbox commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.common import JsonFlag, current_host, dump, emit, fail, host_call, print_report, run_guarded

host_app = typer.Typer(help="Launch and inspect games on the host.", no_args_is_help=True)
runtime_app = typer.Typer(help="Check native, Steam, or Proton runtime needs.", no_args_is_help=True)
sandbox_app = typer.Typer(help="The Docker builder sandbox.", no_args_is_help=True)
InstallList = Annotated[list[str] | None, typer.Option("--install")]


def doctor(adapter: Annotated[str | None, typer.Argument()] = None, as_json: JsonFlag = False) -> None:
    """Report host readiness, or check one installed environment."""
    if adapter:
        from vidyagym.package.install import doctor_package

        print_report(doctor_package(adapter), as_json, ("OK", "NOT OK"))
        return
    from vidyagym.runtime.host.doctor import format_readiness, readiness

    result = readiness()
    emit(result, format_readiness(result), as_json)
    if not result["ok"]:
        raise typer.Exit(1)


@runtime_app.command("check")
def runtime_check(target: Annotated[str | None, typer.Argument()] = None, as_json: JsonFlag = False) -> None:
    """Report what this host still needs to run the game."""
    print_report(host_call(current_host().runtime_check, target), as_json, ("READY", "NOT READY"))


@runtime_app.command("setup")
def runtime_setup(target: Annotated[str | None, typer.Argument()] = None, as_json: JsonFlag = False) -> None:
    """Set up runtime requirements, including native Steam."""
    log = (lambda _line: None) if as_json else typer.echo
    print_report(host_call(current_host().runtime_setup, target, log=log), as_json, ("READY", "NOT READY"))


@host_app.command("serve")
def host_serve(
    workspace: Annotated[Path, typer.Option(help="Directory containing packages.")],
    port: int = 8765, bind: str = "127.0.0.1", token: str | None = None, approve: str = "prompt",
) -> None:
    """Serve host operations for packages in a workspace."""
    from vidyagym.runtime.host import HostServer, auto_approve, prompt_approve

    server = HostServer(
        workspace, approve=auto_approve if approve == "auto" else prompt_approve,
        host=bind, port=port, token=token,
    )
    typer.echo(f"VIDYAGYM_HOST_URL={server.url}\nVIDYAGYM_HOST_TOKEN={server.token}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()


@host_app.command("packages")
def host_packages() -> None:
    """List packages the host can act on."""
    typer.echo(dump(host_call(current_host().packages)))


@host_app.command("game-dirs")
def host_game_dirs(adapter: str) -> None:
    """Show game directory candidates."""
    typer.echo(dump(host_call(current_host().game_dirs, adapter)))


@host_app.command("ls")
def host_ls(adapter: str, path: Annotated[str, typer.Argument()] = ".") -> None:
    """List files in a package's game directory."""
    typer.echo(dump(host_call(current_host().ls, adapter, path)))


@host_app.command("methods")
def host_methods(adapter: str, as_json: JsonFlag = False) -> None:
    """List available launch methods."""
    from vidyagym.runtime.launch.methods import format_methods

    result = host_call(current_host().methods, adapter)
    emit(result, format_methods(result), as_json)


@host_app.command("launch")
def host_launch(
    adapter: str, args: Annotated[list[str] | None, typer.Argument()] = None,
    port: int | None = None, via: str | None = None,
    launcher: str | None = None, window: str | None = None,
) -> None:
    """Launch a package's game and leave it running."""
    typer.echo(dump(host_call(
        current_host().start, adapter, port=port, launcher=launcher,
        via=via, args=args or [], window=window,
    )))


@host_app.command("stop")
def host_stop(
    instance: Annotated[str | None, typer.Argument()] = None,
    all_: Annotated[bool, typer.Option("--all")] = False,
) -> None:
    """Stop one or all launched instances."""
    from vidyagym.runtime.host.doctor import stop_instances

    try:
        typer.echo(dump(host_call(stop_instances, current_host(), instance, all_)))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@host_app.command("status")
def host_status(instance: Annotated[str | None, typer.Argument()] = None) -> None:
    """Show one or all launched instances."""
    remote = current_host()
    typer.echo(dump(host_call(remote.status, instance) if instance else host_call(remote.instances)))


@host_app.command("logs")
def host_logs(instance: str, lines: int = 80) -> None:
    """Tail a launched instance's log."""
    typer.echo(host_call(current_host().logs, instance, lines)["log"])


@host_app.command("install-mod")
def host_install_mod(adapter: str, game_dir: str | None = None) -> None:
    """Install a package's built bridge artifact."""
    from vidyagym.package.install import InstallError

    try:
        typer.echo(dump(host_call(current_host().install_mod, adapter, game_dir)))
    except InstallError as exc:
        fail(dump(exc.to_json()))


def platform_command(
    game: str | None = None, path: Path | None = None, subpath: str = ".", as_json: JsonFlag = False
) -> None:
    """Detect host or game platform."""
    from vidyagym.runtime.launch.detect import detect_game, format_platform
    from vidyagym.runtime.launch.game import LaunchError

    result = run_guarded(
        lambda: current_host().detect(game, subpath) if game else detect_game(path) if path else current_host().platform(),
        errors=(LaunchError, FileNotFoundError, ValueError),
    )
    emit(result, format_platform(result), as_json)


@sandbox_app.command("image")
def sandbox_image(install: InstallList = None, rebuild: bool = False) -> None:
    """Build the builder image."""
    from vidyagym.builder.sandbox import SandboxError, ensure_image

    typer.echo(run_guarded(ensure_image, install or [], rebuild=rebuild, echo=typer.echo, errors=(SandboxError,)))


@sandbox_app.command("shell")
def sandbox_shell(
    workspace: Annotated[Path, typer.Option(help="Host directory mounted at /workspace.")],
    command: Annotated[str | None, typer.Option("--command", "-c")] = None,
    install: InstallList = None, env: list[str] | None = None,
    approve: str | None = None, rebuild_image: bool = False, interactive: bool = False,
    harness: Annotated[
        str | None,
        typer.Option(help="Coding-agent harness whose skill directory to target (default: all)."),
    ] = None,
) -> None:
    """Open the builder sandbox for a coding agent."""
    from vidyagym.builder.harnesses import resolve_harnesses
    from vidyagym.builder.sandbox import SandboxError, run_sandbox

    selected_harnesses = (
        run_guarded(resolve_harnesses, harness, errors=(ValueError,))
        if harness
        else None
    )
    code = run_guarded(
        run_sandbox, workspace, command=command, installs=install or [], env=env or [],
        approve=approve, rebuild=rebuild_image, ask_user=interactive, echo=typer.echo,
        harnesses=selected_harnesses,
        errors=(SandboxError,),
    )
    raise typer.Exit(code)
