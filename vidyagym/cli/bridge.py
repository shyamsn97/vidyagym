"""Bridge protocol commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.common import JsonFlag, fail, print_report, run_guarded

bridge_app = typer.Typer(
    help="The bridge protocol between Python and a game mod.", no_args_is_help=True
)


@bridge_app.command("spec")
def bridge_spec() -> None:
    """Print the bridge protocol specification."""
    typer.echo((Path(__file__).parents[1] / "runtime" / "bridge" / "PROTOCOL.md").read_text(encoding="utf-8"))


@bridge_app.command("check")
def bridge_check(
    adapter: Annotated[str | None, typer.Argument(help="Installed adapter id.")] = None,
    port: int | None = None, host: str | None = None, action: str | None = None,
    reset_options: str | None = None, steps: int = 20, as_json: JsonFlag = False,
) -> None:
    """Check a bridge, launching the game if needed."""
    from vidyagym.runtime.bridge import BridgeError, BridgeProtocolError, check_installed_bridge

    try:
        report = check_installed_bridge(
            adapter, port=port, host=host,
            action=json.loads(action) if action else None,
            reset_options=json.loads(reset_options) if reset_options else None,
            steps=steps, on_launch=lambda line: typer.echo(line, err=True),
        )
    except ValueError as exc:
        fail(str(exc), code=2)
    except (BridgeError, BridgeProtocolError) as exc:
        fail(str(exc))
    from vidyagym.builder.progress import record_workspace_progress

    record_workspace_progress("bridge_check", ok=bool(report.passed), detail=str(adapter or ""))
    print_report(report, as_json, ("BRIDGE OK", "BRIDGE FAILED"))


@bridge_app.command("send")
def bridge_send(
    adapter: Annotated[str | None, typer.Argument(help="Installed adapter id.")] = None,
    message: Annotated[str | None, typer.Argument(help="JSON command (default: observe).")] = None,
    port: int | None = None, host: str | None = None, frame: Path | None = None,
    scale: Annotated[int, typer.Option(min=1)] = 1, watch: float | None = None,
    interval: Annotated[float, typer.Option(min=0.05)] = 1.0, timeout: float = 30.0,
) -> None:
    """Send one command to a running bridge; never launch the game."""
    from vidyagym.runtime.bridge.client import BridgeError, BridgeProtocolError
    from vidyagym.runtime.bridge.tools import BridgeArgumentError, run_send
    from vidyagym.runtime.host import HostError

    try:
        run_send(
            adapter, message, port=port, host=host, frame=frame, scale=scale,
            watch_seconds=watch, interval=interval, timeout=timeout, echo=typer.echo,
        )
    except BridgeArgumentError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except (ValueError, BridgeError, BridgeProtocolError, HostError) as exc:
        fail(str(exc))
    if frame is not None and frame.is_file():
        from vidyagym.builder.progress import record_workspace_progress

        record_workspace_progress("start_frame", ok=True, detail=str(frame))


@bridge_app.command("fake")
def bridge_fake(
    port: int = 7777, fault: list[str] | None = None, fps: float = 60.0, jitter: float = 0.0
) -> None:
    """Serve the reference fake bridge."""
    from vidyagym.runtime.bridge.fake import FakeBridgeServer

    server = run_guarded(
        lambda: FakeBridgeServer(port, faults=set(fault or []), exit_on_close=False, fps=fps, jitter=jitter).start(),
        errors=(ValueError,), code=2,
    )
    typer.echo(f"fake bridge listening on 127.0.0.1:{server.port} (Ctrl-C to stop)")
    try:
        server.wait()
    except KeyboardInterrupt:
        server.stop()
