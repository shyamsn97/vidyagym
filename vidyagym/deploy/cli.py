"""`vidyagym deploy` CLI for provisioning and operating VidyaGym cloud GPU hosts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from vidyagym.deploy.bootstrap.render import render_yaml, scripts_dir
from vidyagym.deploy.config import ClusterSpec, SteamConfig, load_cluster_spec
from vidyagym.deploy.providers.base import ClusterInfo, ClusterProvider, ProviderError
from vidyagym.deploy.providers.modal_provider import ModalProvider
from vidyagym.deploy.providers.skypilot import SkyPilotProvider
from vidyagym.deploy.remote import run_remote_job
from vidyagym.deploy.steam.auth import SteamAuthStore, steam_login
from vidyagym.deploy.steam.fetch import fetch_steam_game

app = typer.Typer(
    name="deploy",
    help="Provision, verify, and operate remote GPU machines for VidyaGym.",
    no_args_is_help=True,
)
steam_app = typer.Typer(help="Authenticate and fetch owned Steam games onto VMs.", no_args_is_help=True)
app.add_typer(steam_app, name="steam")

console = Console()
BUNDLED_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"


def _bundled_config(filename: str) -> Path | None:
    local = Path("configs") / filename
    if local.is_file():
        return local
    bundled = BUNDLED_CONFIGS_DIR / filename
    return bundled if bundled.is_file() else None


def get_provider(
    provider_name: str | None = None,
    *,
    cluster_name: str | None = None,
) -> ClusterProvider:
    if provider_name is None and cluster_name is not None:
        mp = ModalProvider()
        if mp.has_sandbox(cluster_name):
            return mp
    resolved = provider_name or "modal"
    if resolved == "modal":
        return ModalProvider()
    if resolved == "skypilot":
        return SkyPilotProvider()
    raise ProviderError(f"Unsupported provider: {resolved!r}")


def _resolve_config(config: Path | None) -> ClusterSpec:
    if config is not None:
        return load_cluster_spec(config)
    resolved = _bundled_config("modal-l4-dev.yaml")
    if resolved is not None:
        return load_cluster_spec(resolved)
    return ClusterSpec()


def _parse_smoke_json(output: str) -> dict[str, Any] | None:
    prefix = "VIDYAGYM_SMOKE_JSON="
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if prefix in stripped:
            try:
                parsed = json.loads(stripped.split(prefix, 1)[1].strip())
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def _print_clusters_table(clusters: list[ClusterInfo]) -> None:
    if not clusters:
        console.print("[dim]No active clusters.[/dim]")
        return
    table = Table(title="VidyaGym Clusters")
    for col in ("Name", "Status", "Cloud", "Region", "Resources", "Autostop", "Head IP"):
        table.add_column(col)
    for c in clusters:
        style = "green" if c.status == "UP" else "yellow"
        autostop = (
            f"{c.autostop_minutes}m ({'down' if c.to_down else 'stop'})"
            if c.autostop_minutes is not None
            else "-"
        )
        table.add_row(
            c.name,
            f"[{style}]{c.status}[/{style}]",
            c.cloud or "-",
            c.region or "-",
            c.resources or c.accelerators or "-",
            autostop,
            c.head_ip or "-",
        )
    console.print(table)


@app.command()
def doctor(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Check cloud provider credentials and GPU readiness."""
    spec = _resolve_config(config)
    provider = get_provider(provider_name or spec.provider)
    report = provider.check(project=spec.project)
    if as_json:
        typer.echo(json.dumps({"ok": report.ok, **report.model_dump(mode="json")}, indent=2))
    else:
        table = Table(title="vidyagym deploy doctor")
        for col in ("Check", "Status", "Detail"):
            table.add_column(col)
        for item in report.checks:
            status_cell = "[green]PASS[/green]" if item.ok else "[red]FAIL[/red]"
            detail = item.detail + (f"\n[dim]fix: {item.fix}[/dim]" if not item.ok and item.fix else "")
            table.add_row(item.name, status_cell, detail)
        console.print(table)
    if not report.ok:
        raise typer.Exit(1)


@app.command()
def up(
    name: Annotated[str | None, typer.Option("--name", "-n")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    spot: Annotated[bool | None, typer.Option("--spot/--on-demand")] = None,
    no_setup: Annotated[bool, typer.Option("--no-setup")] = False,
    port: Annotated[list[int] | None, typer.Option("--port")] = None,
    volume: Annotated[str | None, typer.Option("--volume")] = None,
) -> None:
    """Provision and bootstrap a GPU VM or Modal GPU Sandbox."""
    spec = _resolve_config(config)
    updates: dict[str, Any] = {}
    if name is not None:
        updates["name"] = name
    if provider_name is not None:
        updates["provider"] = provider_name
    if spot is not None:
        updates["use_spot"] = spot
    if updates:
        spec = spec.model_copy(update=updates)

    provider = get_provider(spec.provider)
    console.print(
        f"[bold]Launching cluster[/bold] [cyan]{spec.name}[/cyan] "
        f"({spec.provider}/{spec.infra}, {spec.accelerators})"
    )
    if isinstance(provider, ModalProvider):
        info = provider.up(
            spec,
            no_setup=no_setup,
            encrypted_ports=tuple(port) if port else (8765,),
            volume_name=volume,
        )
    else:
        info = provider.up(spec, no_setup=no_setup)
    _print_clusters_table([info])


@app.command()
def status(
    name: Annotated[str | None, typer.Argument()] = None,
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    refresh: Annotated[bool, typer.Option("--refresh/--no-refresh")] = True,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show provisioned GPU clusters and autostop settings."""
    provider = get_provider(provider_name, cluster_name=name)
    clusters = provider.status(name, refresh=refresh)
    if as_json:
        typer.echo(json.dumps([c.model_dump(mode="json") for c in clusters], indent=2))
    else:
        _print_clusters_table(clusters)


@app.command()
def down(
    name: Annotated[str, typer.Argument(help="Cluster name to terminate.")],
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
    """Terminate a GPU cluster and delete its sandbox/VM."""
    if not yes:
        typer.confirm(f"Terminate cluster {name!r}?", abort=True)
    provider = get_provider(provider_name, cluster_name=name)
    provider.down(name)
    console.print(f"[green]Terminated cluster {name!r}.[/green]")


@app.command()
def ssh(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    command: Annotated[list[str] | None, typer.Argument()] = None,
) -> None:
    """Open an interactive SSH shell on a SkyPilot cluster."""
    provider = get_provider("skypilot")
    cmd = ["ssh", provider.ssh_target(name), *(command or ())]
    raise typer.Exit(subprocess.run(cmd, check=False).returncode)


@app.command()
def autostop(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    idle_minutes: Annotated[int, typer.Option("--idle-minutes", "-i", min=1)] = 30,
    down_on_idle: Annotated[bool, typer.Option("--down/--stop-only")] = True,
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
) -> None:
    """Update a cluster's autostop policy."""
    provider = get_provider(provider_name, cluster_name=name)
    provider.set_autostop(name, idle_minutes, down=down_on_idle)
    console.print(f"[green]Updated {name!r} autostop: {idle_minutes}m.[/green]")


@app.command()
def smoke(
    name: Annotated[str, typer.Argument(help="Cluster name to verify.")],
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Verify GPU, Xorg, Vulkan, Capture, and Proton/DXVK on a remote host."""
    provider = get_provider(provider_name, cluster_name=name)
    result = provider.launch_job(name, "bash smoke.sh", workdir=scripts_dir(), capture_output=True)
    summary = _parse_smoke_json(result.output)
    if as_json:
        typer.echo(json.dumps(summary or {"ok": result.ok, "exit_code": result.exit_code, "checks": []}, indent=2))
    elif summary is not None:
        table = Table(title=f"vidyagym deploy smoke ({name})")
        for col in ("Check", "Status", "Detail"):
            table.add_column(col)
        for item in summary.get("checks", []):
            ok = bool(item.get("ok"))
            table.add_row(str(item.get("name")), "[green]PASS[/green]" if ok else "[red]FAIL[/red]", str(item.get("detail", "")))
        console.print(table)
    if not (result.ok and (summary is None or bool(summary.get("ok")))):
        raise typer.Exit(1)


@app.command()
def render(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    name: Annotated[str | None, typer.Option("--name", "-n")] = None,
) -> None:
    """Print the rendered SkyPilot task YAML for a cluster config."""
    spec = _resolve_config(config)
    if name is not None:
        spec = spec.model_copy(update={"name": name})
    typer.echo(render_yaml(spec), nl=False)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    command: Annotated[list[str], typer.Argument(help="Command to execute on the host (after `--`).")],
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    workspace: Annotated[Path | None, typer.Option("--workspace", "-w", help="Local workspace synced up before the run and back down on exit (even on failure).")] = None,
    sync_workspace: Annotated[bool, typer.Option("--sync-workspace/--no-sync-workspace", help="Pull the full workspace back after running when --workspace is set.")] = True,
    sync_evidence: Annotated[bool, typer.Option("--sync-evidence/--no-sync-evidence")] = True,
    with_steam_auth: Annotated[bool, typer.Option("--with-steam-auth", help="Transiently expose local Steam auth token so `vidyagym games install` works remotely (wiped on exit).")] = False,
) -> None:
    """Run a command directly on the remote GPU host."""
    provider = get_provider(provider_name, cluster_name=name)
    result, pulled = run_remote_job(
        provider,
        name,
        command,
        workspace=workspace,
        sync_workspace=sync_workspace,
        sync_evidence=sync_evidence,
        with_steam_auth=with_steam_auth,
    )
    if pulled:
        label = "Synced workspace back:" if sync_workspace else "Synced evidence back:"
        console.print(f"[green]{label}[/green] " + ", ".join(str(p) for p in pulled))
    if not result.ok:
        raise typer.Exit(result.exit_code or 1)


@app.command("sync")
def sync_cmd(
    name: Annotated[str, typer.Argument(help="Cluster or Modal sandbox name.")],
    src: Annotated[str, typer.Argument(help="Source path (remote when --direction down, local when up).")],
    dst: Annotated[str, typer.Argument(help="Destination path.")],
    direction: Annotated[Literal["down", "up"], typer.Option("--direction", "-d")] = "down",
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
) -> None:
    """Sync files or directories between local machine and a remote GPU cluster."""
    if direction == "down":
        Path(dst).expanduser().mkdir(parents=True, exist_ok=True)
    provider = get_provider(provider_name, cluster_name=name)
    provider.rsync(name, src, dst, direction=direction)
    console.print(f"[green]Synced ({direction}):[/green] {src} -> {dst}")


@steam_app.command("login")
def steam_login_cmd(
    username: Annotated[str | None, typer.Option("--username", "-u")] = None,
    qr: Annotated[bool, typer.Option("--qr/--password")] = True,
) -> None:
    """Authenticate locally with Steam via QR code and store a revocable token (chmod 600)."""
    status_info = steam_login(SteamConfig(), username=username, use_qr=qr)
    console.print(
        f"[green]Steam token saved at {status_info.config_path}[/green] "
        f"(user={status_info.username or 'qr'}, perms_0600={status_info.permissions_ok})"
    )


@steam_app.command("status")
def steam_status_cmd() -> None:
    """Show local Steam token status."""
    st = SteamAuthStore().status()
    if st.logged_in:
        console.print(f"[green]Logged in[/green] (user={st.username or 'unknown'}, path={st.config_path})")
    else:
        console.print("[yellow]Not logged in.[/yellow] Run `vidyagym deploy steam login`.")


@steam_app.command("logout")
def steam_logout_cmd() -> None:
    """Delete locally stored Steam login tokens."""
    SteamAuthStore().logout()
    console.print("[green]Removed local Steam token directory.[/green]")


@steam_app.command("fetch")
def steam_fetch_cmd(
    cluster: Annotated[str, typer.Argument(help="Target cluster name.")],
    game: Annotated[str | None, typer.Argument(help="Game name (e.g. 'Counter-Strike 2', 'cs2') or App ID.")] = None,
    app_id: Annotated[int | None, typer.Option("--app-id", help="Explicit Steam App ID (optional if game name given).")] = None,
    provider_name: Annotated[str | None, typer.Option("--provider")] = None,
    os_name: Annotated[Literal["linux", "windows"] | None, typer.Option("--os")] = None,
    install_name: Annotated[str | None, typer.Option("--install-name")] = None,
    branch: Annotated[str, typer.Option("--branch")] = "public",
    pubfile: Annotated[int | None, typer.Option("--pubfile")] = None,
    bucket: Annotated[str | None, typer.Option("--bucket")] = None,
) -> None:
    """Fetch an owned Steam game (by name or App ID) or Workshop item onto `cluster`."""
    from vidyagym.deploy.steam.install import resolve_steam_game

    if app_id is None:
        if not game:
            raise typer.BadParameter("Provide a game name (e.g. 'Counter-Strike 2') or --app-id.")
        resolved = resolve_steam_game(game, os_override=os_name, install_name=install_name)
        app_id = resolved.app_id
        os_name = resolved.os_name
        install_name = resolved.install_dir
    provider = get_provider(provider_name, cluster_name=cluster)
    res = fetch_steam_game(
        provider, cluster, app_id,
        os_name=os_name or "linux", install_name=install_name, branch=branch,
        pubfile=pubfile, gcs_bucket=bucket,
    )
    console.print(f"[green]Fetched Steam app {res.app_id}[/green] ({res.os_name}/{res.branch}) -> {res.install_dir}")


def main() -> None:
    app()
