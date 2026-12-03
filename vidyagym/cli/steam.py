"""Steam authentication and depot download commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.common import JsonFlag, emit, run_guarded

steam_app = typer.Typer(
    help="Authenticate with Steam (QR) and fetch owned game depots.",
    no_args_is_help=True,
)


@steam_app.command("login")
def steam_login_cmd(
    username: Annotated[
        str | None,
        typer.Option("--username", "-u", help="Optional Steam account name (uses password/2FA instead of QR)."),
    ] = None,
    qr: Annotated[
        bool,
        typer.Option("--qr/--password", help="Use Steam Guard mobile QR login (default)."),
    ] = True,
    as_json: JsonFlag = False,
) -> None:
    """Sign in to Steam via QR code and store a revocable token under ~/.vidyagym/steam/."""
    from vidyagym.runtime.steam import SteamError, steam_login

    status = run_guarded(steam_login, username=username, use_qr=qr, errors=(SteamError,))
    emit(
        status.to_dict(),
        [
            f"Steam token saved at {status.config_path} "
            f"(user={status.username or 'qr'}, perms_0600={status.permissions_ok})"
        ],
        as_json,
    )


@steam_app.command("status")
def steam_status_cmd(as_json: JsonFlag = False) -> None:
    """Show local Steam token status."""
    from vidyagym.runtime.steam import SteamAuthStore

    status = SteamAuthStore().status()
    line = (
        f"Logged in (user={status.username or 'unknown'}, path={status.config_path}, "
        f"perms_0600={status.permissions_ok})"
        if status.logged_in
        else "Not logged in. Run `vidyagym steam login`."
    )
    emit(status.to_dict(), [line], as_json)


@steam_app.command("logout")
def steam_logout_cmd() -> None:
    """Delete locally stored Steam login tokens."""
    from vidyagym.runtime.steam import SteamAuthStore

    SteamAuthStore().logout()
    typer.echo("Removed local Steam token directory.")


@steam_app.command("fetch")
def steam_fetch_cmd(
    app_id: Annotated[int, typer.Argument(help="Steam App ID to download.")],
    os_name: Annotated[
        str,
        typer.Option("--os", help="Target depot OS (linux, windows, or macos)."),
    ] = "linux",
    branch: Annotated[str, typer.Option("--branch", help="Steam depot branch.")] = "public",
    install_name: Annotated[
        str | None,
        typer.Option("--install-name", help="Folder name under steamapps/common/."),
    ] = None,
    dest_dir: Annotated[
        Path | None,
        typer.Option("--dir", help="Explicit destination directory instead of Steam library."),
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """Download an owned Steam game depot locally using the saved revocable token."""
    from vidyagym.runtime.steam import SteamError, fetch_depot

    if os_name not in {"linux", "windows", "macos"}:
        raise typer.BadParameter(f"expected linux, windows, or macos; got {os_name!r}")

    result = run_guarded(
        fetch_depot,
        app_id,
        os_name=os_name,  # type: ignore[arg-type]
        branch=branch,
        install_name=install_name,
        dest_dir=dest_dir,
        errors=(SteamError,),
    )
    emit(
        result.to_dict(),
        [f"Fetched Steam app {result.app_id} ({result.os_name}/{result.branch}) -> {result.install_dir}"],
        as_json,
    )
