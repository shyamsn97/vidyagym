"""Package, install, and game-discovery commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from vidyagym.cli.common import JsonFlag, current_host, dump, emit, emit_lines, host_call, print_report, run_guarded

package_app = typer.Typer(help="Check generated environment packages.", no_args_is_help=True)
games_app = typer.Typer(help="Find installed games and scan one.", no_args_is_help=True)


def init_cmd(
    directory: Annotated[Path, typer.Argument(help="Workspace directory to initialize.")] = Path("."),
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing .gitignore / NOTES.md.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Install the build and collection skills, `.gitignore`, and `NOTES.md` in a workspace."""
    from vidyagym.package.workspace import init_workspace

    result = run_guarded(
        init_workspace,
        directory,
        force=force,
        errors=(FileNotFoundError, OSError),
    )
    lines = [
        f"initialized workspace: {result['root']}",
        *(f"  skill: {p}" for p in result["skills"]),
        *(f"  created: {p}" for p in result["created"]),
    ]
    emit(result, lines, as_json)


def new_package(
    adapter_id: Annotated[str, typer.Argument(help="Adapter id, e.g. minecraft.")],
    directory: Annotated[Path | None, typer.Option("--dir")] = None,
    platform_: Annotated[str | None, typer.Option("--platform")] = None,
    game: Annotated[str | None, typer.Option(help="Installed game name, app id, or folder.")] = None,
    game_dir: Annotated[str | None, typer.Option()] = None,
    port: int | None = None,
    task: str = "main",
    display_name: str | None = None,
    source: Annotated[Path | None, typer.Option("--from")] = None,
    force: bool = False,
) -> None:
    """Scaffold an environment package, or copy an existing package."""
    from vidyagym.package.scaffold import create_package

    emit_lines(run_guarded(
        create_package, adapter_id, directory=directory, platform=platform_, game=game,
        game_dir=game_dir, port=port, task=task, display_name=display_name,
        source=source, force=force, log=typer.echo,
        errors=(FileExistsError, FileNotFoundError, ValueError),
    ))


@package_app.command("check")
def package_check(
    directory: Annotated[Path, typer.Argument()] = Path("."),
    allow_unqualified: Annotated[bool, typer.Option()] = False,
    as_json: JsonFlag = False,
) -> None:
    """Validate manifest, layout, plugin, and qualification."""
    from vidyagym.package.check import check_package

    print_report(check_package(directory, require_qualification=not allow_unqualified), as_json, ("OK", "NOT OK"))


def _install_failure(exc: Any, as_json: bool) -> None:
    from vidyagym.package.install import format_install_error

    typer.echo(dump(exc.to_json()) if as_json else format_install_error(exc), err=not as_json)
    raise typer.Exit(1)


def install(
    directory: Annotated[Path, typer.Argument(help="Environment package directory.")],
    game_dir: Path | None = None,
    pip: bool = True,
    build: bool = True,
    clean_build: Annotated[bool, typer.Option("--clean-build", help="Wipe build dirs and isolate HOME/XDG_CACHE_HOME to test a cold build.")] = False,
    install_deps: Annotated[bool | None, typer.Option("--install-deps/--no-install-deps", help="Auto-install declared apt/brew packages (default: auto when root on Linux).")] = None,
    verify: bool = False,
    as_json: JsonFlag = False,
) -> None:
    """Install an environment package and its bridge."""
    from vidyagym.package.install import InstallError, format_install
    from vidyagym.package.install import install as do_install

    try:
        result = do_install(directory, game_dir=game_dir, pip=pip, build=build, clean_build=clean_build, install_deps=install_deps, verify=verify)
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    emit(result, format_install(result), as_json)


def uninstall(adapter_id: str, pip: bool = True, as_json: JsonFlag = False) -> None:
    """Remove exactly what `vidyagym install` added."""
    from vidyagym.package.install import InstallError
    from vidyagym.package.install import uninstall as do_uninstall

    try:
        result = do_uninstall(adapter_id, pip=pip)
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    emit(result, [f"uninstalled {adapter_id}: removed {result['removed']}"], as_json)


def _format_snapshot(snapshot: Any) -> list[str]:
    lines = [
        f"bundle: {snapshot.id} ({snapshot.display_name})",
        f"  root: {snapshot.root}",
        f"  game_dir: {snapshot.game_dir or 'unresolved'}",
        f"  tasks: {', '.join(snapshot.tasks) or 'none'}",
        f"  source_sha256: {snapshot.source_fingerprint.sha256}",
    ]
    if snapshot.game_fingerprint is not None:
        lines.append(f"  game_sha256: {snapshot.game_fingerprint.sha256}")
    if snapshot.attachment is not None:
        att = snapshot.attachment
        lines.append(
            f"  attachment: {att.state} (gen {att.generation}, install_id={att.install_id[:12]})"
        )
    else:
        lines.append("  attachment: detached")
    if snapshot.mods:
        lines.append("  mods:")
        for mod in snapshot.mods:
            lines.append(f"    - [{mod.status}] {mod.source or '?'} -> {mod.relative_target}")
    if snapshot.session is not None:
        sess = snapshot.session
        lines.append(
            f"  session: state={sess.state} pid={sess.pid} port={sess.port} alive={sess.alive}"
        )
    if snapshot.trace is not None:
        lines.append(f"  trace: {len(snapshot.trace.steps)} step(s) (updated {snapshot.trace.updated_at})")
        for step in snapshot.trace.steps[-5:]:
            mark = "ok" if step.ok else "FAIL"
            lines.append(f"    - [{mark}] {step.stage}: {step.summary}")
    return lines


def inspect_bundle(
    target: Annotated[str, typer.Argument(help="Bundle directory or adapter id.")] = ".",
    as_json: JsonFlag = False,
) -> None:
    """Inspect a bundle's mod files, game attachment, live session, and creation trace."""
    from vidyagym.package.bundle import bundle
    from vidyagym.package.manifest import ManifestError
    from vidyagym.package.package import PackageNotFound

    found = run_guarded(bundle, target, errors=(PackageNotFound, ManifestError, FileNotFoundError))
    snap = found.snapshot()
    emit(snap.model_dump(mode="json"), _format_snapshot(snap), as_json)


def attach_bundle(
    target: Annotated[str, typer.Argument(help="Bundle directory or adapter id.")] = ".",
    game_dir: Path | None = None,
    pip: bool = True,
    build: bool = False,
    verify: bool = False,
    as_json: JsonFlag = False,
) -> None:
    """Transactionally attach a bundle's mod files into the game directory."""
    from vidyagym.package.bundle import bundle
    from vidyagym.package.install import InstallError
    from vidyagym.package.manifest import ManifestError
    from vidyagym.package.package import PackageNotFound

    found = run_guarded(bundle, target, errors=(PackageNotFound, ManifestError, FileNotFoundError))
    try:
        att = found.attach(game_dir=game_dir, pip=pip, build=build, verify=verify)
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    lines = [
        f"attached {found.id} ({att.state}, gen {att.generation})",
        *(f"  [{m.status}] {m.source} -> {m.target}" for m in att.files),
    ]
    emit(att.model_dump(mode="json"), lines, as_json)


def detach_bundle(
    target: Annotated[str, typer.Argument(help="Bundle directory or adapter id.")],
    pip: bool = False,
    as_json: JsonFlag = False,
) -> None:
    """Cleanly detach a bundle's mod files from the game directory and restore backups."""
    from vidyagym.package.bundle import bundle
    from vidyagym.package.install import InstallError
    from vidyagym.package.install import uninstall as do_uninstall
    from vidyagym.package.manifest import ManifestError
    from vidyagym.package.package import PackageNotFound

    adapter_id = target
    try:
        adapter_id = bundle(target).id
    except (PackageNotFound, ManifestError, FileNotFoundError):
        pass
    try:
        result = do_uninstall(adapter_id, pip=pip)
    except InstallError as exc:
        _install_failure(exc, as_json)
        return
    emit(result, [f"detached {adapter_id}: removed {result['removed']}"], as_json)


@games_app.command("list")
def games_list(as_json: JsonFlag = False) -> None:
    """List installed games across stores, launchers, and OS game folders."""
    from vidyagym.package.discovery import format_games

    games = host_call(current_host().games)["games"]
    emit(games, format_games(games), as_json)


@games_app.command("search")
def games_search(query: str, as_json: JsonFlag = False) -> None:
    """Search installed games by name across stores, launchers, and OS game roots."""
    from vidyagym.package.discovery import format_games

    games = host_call(current_host().games, query)["games"]
    emit(
        games,
        format_games(games) if games else [f"no installed game matches {query!r}"],
        as_json,
    )


@games_app.command("scan")
def games_scan(game: str, as_json: JsonFlag = False) -> None:
    """Scan one installed game's platform, engine, and modding routes."""
    from vidyagym.package.discovery import format_scan

    report = host_call(current_host().scan, game)
    emit(report, [format_scan(report)], as_json)


@games_app.command("install")
def games_install(
    game: Annotated[str, typer.Argument(help="Game name (e.g. 'Counter-Strike 2', 'cs2') or store App ID.")],
    store: Annotated[str, typer.Option("--store", help="Game store backend (currently: steam).")] = "steam",
    os_name: Annotated[str | None, typer.Option("--os", help="Override depot OS (linux or windows).")] = None,
    install_name: Annotated[str | None, typer.Option("--install-name", help="Override install folder name.")] = None,
    branch: Annotated[str, typer.Option("--branch", help="Store branch (default: public).")] = "public",
    force: Annotated[bool, typer.Option("--force", help="Re-download even if already installed.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Resolve a game by name and install an owned copy onto this machine."""
    if store.lower() != "steam":
        raise typer.BadParameter(f"Store {store!r} is not yet supported (supported: steam).")
    from vidyagym.deploy.steam.install import install_local_steam_game

    result = install_local_steam_game(
        game,
        os_name=os_name,  # type: ignore[arg-type]
        install_name=install_name,
        branch=branch,
        force=force,
    )
    status = "already installed" if result["already_installed"] else "installed"
    emit(
        result,
        [f"{status}: {result['name']} (app {result['app_id']}, {result['os']}) -> {result['install_dir']}"],
        as_json,
    )


@games_app.command("fingerprint")
def games_fingerprint(
    game: Annotated[
        str,
        typer.Argument(help="Installed game name, app id, install folder, or package directory."),
    ],
    as_json: JsonFlag = False,
) -> None:
    """Read an installed game's deterministic compatibility fingerprint."""
    from vidyagym.package.discovery import GameNotFound, scan_game
    from vidyagym.package.fingerprints import (
        game_fingerprint,
        manifest_game_fingerprint,
    )
    from vidyagym.package.manifest import MANIFEST_NAME

    path = Path(game).expanduser()
    if (path / MANIFEST_NAME).is_file() or path.name == MANIFEST_NAME:
        value = run_guarded(
            manifest_game_fingerprint,
            path,
            errors=(FileNotFoundError, ValueError),
        )
    else:
        report = run_guarded(scan_game, game, errors=(GameNotFound, FileNotFoundError))
        app = report.get("appid")
        value = game_fingerprint(
            report["path"],
            platform=report.get("platform"),
            steam_app=(
                int(app)
                if report.get("store") == "steam" and str(app).isdigit()
                else None
            ),
            executable=report.get("executable"),
        )
    data = value.model_dump(mode="json")
    lines = [f"sha256: {value.sha256}", f"platform: {value.platform}"]
    if value.steam_app is not None:
        lines.append(
            f"steam: {value.steam_app}"
            + (f" build {value.steam_build_id}" if value.steam_build_id else "")
        )
    if value.executable:
        lines.append(
            f"executable: {value.executable.path} {value.executable.sha256}"
        )
    lines.extend(
        f"managed: {item.path} {item.sha256}" for item in value.managed_assemblies
    )
    emit(data, lines, as_json)
