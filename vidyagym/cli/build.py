"""Environment-building and discovery commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from vidyagym.cli.common import JsonFlag, current_host, dump, emit, emit_lines, host_call, print_report, run_guarded

skills_app = typer.Typer(help="Inspect and install VidyaGym's agent skills.", no_args_is_help=True)
package_app = typer.Typer(help="Check generated environment packages.", no_args_is_help=True)
games_app = typer.Typer(help="Find installed games and scan one.", no_args_is_help=True)


@skills_app.command("list")
def skills_list() -> None:
    """List the skills shipped with this VidyaGym version."""
    from vidyagym.builder.skill_resources import skill_names

    emit_lines(skill_names())


@skills_app.command("path")
def skills_path(
    vendor: Annotated[bool, typer.Option("--vendor", help="Print universal-modder resources.")] = False,
) -> None:
    """Print the packaged skill or vendored resource directory."""
    from vidyagym.builder.skill_resources import skills_root, vendor_resources_root

    typer.echo(vendor_resources_root() if vendor else skills_root())


@skills_app.command("install")
def skills_install(
    project: Annotated[Path, typer.Option("--project", file_okay=False, resolve_path=True)] = Path("."),
    harness: Annotated[str | None, typer.Option("--harness", help="Target harness (claude, codex, pi, cursor, or all).")] = None,
    global_: Annotated[bool, typer.Option("--global", "-g", help="Install into user home skill directories.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Update installed skills.")] = False,
) -> None:
    """Install versioned VidyaGym + vendored skills for one or more harnesses."""
    from vidyagym.builder.harnesses import HarnessNotFound
    from vidyagym.builder.skill_resources import install_skills

    emit_lines(
        str(p)
        for p in run_guarded(
            install_skills,
            project,
            force=force,
            harness=harness,
            global_=global_,
            errors=(ValueError, FileExistsError, HarnessNotFound),
        )
    )


def harnesses(as_json: JsonFlag = False) -> None:
    """List available coding-agent harnesses."""
    from vidyagym.builder.harnesses import list_harnesses

    items = [
        {
            "name": h.name,
            "binary": h.binary,
            "available": h.available(),
            "project_skill_dir": h.project_skill_dir,
            "global_skill_dir": h.global_skill_dir,
        }
        for h in list_harnesses()
    ]
    emit(
        items,
        (
            f"{i['name']:8s} {'ready' if i['available'] else ('ide' if i['binary'] is None else 'missing'):8s} {i['project_skill_dir']}"
            for i in items
        ),
        as_json,
    )


def build_environment(
    prompt: Annotated[str, typer.Argument(help="Plain-English instruction for what environment to build.")],
    directory: Annotated[Path, typer.Option("--dir", help="Builder workspace directory.")] = Path("."),
    harness: Annotated[str, typer.Option("--harness", help="Coding agent harness (claude, codex, pi).")] = "claude",
    sandbox: Annotated[bool, typer.Option("--sandbox", help="Run the agent inside the Docker builder sandbox.")] = False,
    hands_off: Annotated[bool, typer.Option("--hands-off", help="Run non-interactively.")] = False,
    max_budget_usd: Annotated[
        float | None,
        typer.Option("--max-budget-usd", help="Max API spend in USD (passed to Claude Code)."),
    ] = None,
    timeout: Annotated[
        str | None,
        typer.Option("--timeout", help="Wall-clock budget, e.g. '30m', '1h', '900s'."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Prepare workspace and print command without launching.")] = False,
    as_json: JsonFlag = False,
) -> None:
    """Sync workspace skills and launch a coding agent with your plain-English prompt."""
    from vidyagym.builder.harnesses import HarnessNotFound, get_harness
    from vidyagym.builder.workspace import WorkspaceBuilder, parse_timeout

    selected = run_guarded(get_harness, harness, errors=(HarnessNotFound,))
    timeout_s = run_guarded(parse_timeout, timeout, errors=(ValueError,))
    builder = WorkspaceBuilder(directory, harnesses=[selected])
    interactive = not hands_off
    cmd = run_guarded(
        builder.command,
        selected.name,
        prompt=prompt,
        interactive=interactive,
        max_budget_usd=max_budget_usd,
        errors=(RuntimeError,),
    )
    if dry_run:
        written = builder.prepare(interactive=interactive)
        payload = {
            "workspace": str(builder.workspace),
            "harness": selected.name,
            "sandbox": sandbox,
            "max_budget_usd": max_budget_usd,
            "timeout_s": timeout_s,
            "command": cmd,
            "written": len(written),
        }
        emit(payload, [f"workspace: {builder.workspace}", f"command: {' '.join(cmd)}"], as_json)
        return
    code = builder.launch(
        selected.name,
        prompt=prompt,
        interactive=interactive,
        sandbox=sandbox,
        max_budget_usd=max_budget_usd,
        timeout_s=timeout_s,
    )
    if code:
        raise typer.Exit(code)


def new_package(
    adapter_id: Annotated[str, typer.Argument(help="Adapter id, e.g. minecraft.")],
    directory: Annotated[Path | None, typer.Option("--dir")] = None,
    platform_: Annotated[str | None, typer.Option("--platform")] = None,
    game: Annotated[str | None, typer.Option(help="Installed game name, app id, or folder.")] = None,
    game_dir: Annotated[str | None, typer.Option()] = None, port: int | None = None,
    task: str = "main", display_name: str | None = None,
    source: Annotated[Path | None, typer.Option("--from")] = None, force: bool = False,
) -> None:
    """Scaffold an environment package, or copy an existing package."""
    from vidyagym.package.scaffold import create_package

    emit_lines(run_guarded(
        create_package, adapter_id, directory=directory, platform=platform_, game=game,
        game_dir=game_dir, port=port, task=task, display_name=display_name,
        source=source, force=force, log=typer.echo,
        errors=(FileExistsError, FileNotFoundError, ValueError),
    ))


def docs(
    directory: Annotated[Path, typer.Argument()] = Path("."),
    check: Annotated[bool, typer.Option(help="Exit 1 if generated docs are stale.")] = False,
) -> None:
    """Regenerate package documentation."""
    from vidyagym.package.docs import check_or_write_docs

    lines, ok = check_or_write_docs(directory, check=check)
    emit_lines(lines)
    if not ok:
        raise typer.Exit(1)


@package_app.command("check")
def package_check(
    directory: Annotated[Path, typer.Argument()] = Path("."),
    allow_unqualified: Annotated[bool, typer.Option()] = False, as_json: JsonFlag = False,
) -> None:
    """Validate manifest, layout, plugin, docs, and qualification."""
    from vidyagym.package.check import check_package

    print_report(check_package(directory, require_qualification=not allow_unqualified), as_json, ("OK", "NOT OK"))


def _install_failure(exc: Any, as_json: bool) -> None:
    from vidyagym.package.install import format_install_error

    typer.echo(dump(exc.to_json()) if as_json else format_install_error(exc), err=not as_json)
    raise typer.Exit(1)


def install(
    directory: Annotated[Path, typer.Argument(help="Environment package directory.")],
    game_dir: Path | None = None, pip: bool = True, build: bool = True,
    verify: bool = False, as_json: JsonFlag = False,
) -> None:
    """Install an environment package and its bridge."""
    from vidyagym.package.install import InstallError, format_install
    from vidyagym.package.install import install as do_install

    try:
        result = do_install(directory, game_dir=game_dir, pip=pip, build=build, verify=verify)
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
    from vidyagym.builder.discovery import format_games

    games = host_call(current_host().games)["games"]
    emit(games, format_games(games), as_json)


@games_app.command("search")
def games_search(query: str, as_json: JsonFlag = False) -> None:
    """Search installed games by name across stores, launchers, and OS game roots."""
    from vidyagym.builder.discovery import format_games

    games = host_call(current_host().games, query)["games"]
    emit(
        games,
        format_games(games) if games else [f"no installed game matches {query!r}"],
        as_json,
    )


@games_app.command("scan")
def games_scan(game: str, as_json: JsonFlag = False) -> None:
    """Scan one installed game's platform, engine, and modding routes."""
    from vidyagym.builder.discovery import format_scan

    report = host_call(current_host().scan, game)
    emit(report, [format_scan(report)], as_json)


@games_app.command("fingerprint")
def games_fingerprint(
    game: Annotated[
        str,
        typer.Argument(help="Installed game name, app id, install folder, or package directory."),
    ],
    as_json: JsonFlag = False,
) -> None:
    """Read an installed game's deterministic compatibility fingerprint."""
    from vidyagym.builder.discovery import GameNotFound, scan_game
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


def universal_modder(ctx: typer.Context) -> None:
    """Run the vendored universal-modder tools."""
    from vidyagym.vendor.universal_modder.um.cli import main as um_main

    um_main(list(ctx.args) or ["--help"])
