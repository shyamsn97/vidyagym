"""`vg-infra` CLI for provisioning and operating VidyaGym cloud GPU hosts."""

from __future__ import annotations

import json
import signal
import subprocess
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.table import Table

from vidyagym.deploy.bootstrap.image import (
    bake_gcp_image,
    latest_baked_image,
    list_baked_images,
)
from vidyagym.deploy.bootstrap.render import render_yaml, scripts_dir
from vidyagym.deploy.config import (
    DEFAULT_BAKED_IMAGE_FAMILY,
    ClusterSpec,
    SteamConfig,
    load_cluster_spec,
)
from vidyagym.deploy.fleet import (
    GpuPoolSpec,
    ManagedFleetSpec,
    cancel_managed_fleet,
    gpu_pool_status,
    launch_managed_fleet,
    managed_fleet_queue,
    start_gpu_pool,
    stop_gpu_pool,
)
from vidyagym.deploy.providers.base import ClusterInfo, ClusterProvider, ProviderError
from vidyagym.deploy.providers.gcp_windows import GcpWindowsProvider
from vidyagym.deploy.providers.modal_provider import ModalProvider
from vidyagym.deploy.providers.skypilot import SkyPilotProvider
from vidyagym.deploy.remote import (
    run_local_with_remote_host,
    run_remote_job,
    start_remote_host_session,
)
from vidyagym.deploy.steam.auth import SteamAuthStore, steam_login
from vidyagym.deploy.steam.fetch import fetch_steam_game
from vidyagym.deploy.steam.offline import sync_steam_offline

app = typer.Typer(
    name="deploy",
    help="Provision, verify, and operate remote GPU machines for VidyaGym.",
    no_args_is_help=True,
)
steam_app = typer.Typer(help="Authenticate and fetch owned Steam games onto VMs.", no_args_is_help=True)
image_app = typer.Typer(help="Bake and inspect private pre-provisioned GCP VM images.", no_args_is_help=True)
fleet_app = typer.Typer(
    help="Run multi-instance GPU pools and multi-VM spot rollout fleets.",
    no_args_is_help=True,
)
app.add_typer(steam_app, name="steam")
app.add_typer(image_app, name="image")
app.add_typer(fleet_app, name="fleet")

console = Console()

BUNDLED_CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG = Path("configs/gcp-l4-dev.yaml")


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
    resolved = provider_name or "skypilot"
    if resolved == "skypilot":
        return SkyPilotProvider()
    if resolved == "modal":
        return ModalProvider()
    if resolved == "gcp-windows":
        return GcpWindowsProvider()
    raise ProviderError(f"Unsupported provider: {resolved!r}")


def _resolve_config(config: Path | None) -> ClusterSpec:
    if config is not None:
        return load_cluster_spec(config)
    resolved = _bundled_config("gcp-l4-dev.yaml")
    if resolved is not None:
        return load_cluster_spec(resolved)
    return ClusterSpec()


def _parse_smoke_json(output: str) -> dict[str, Any] | None:
    prefix = "VIDYAGYM_SMOKE_JSON="
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if prefix in stripped:
            payload = stripped.split(prefix, 1)[1].strip()
            try:
                parsed = json.loads(payload)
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
    table.add_column("Name", style="bold cyan")
    table.add_column("Status")
    table.add_column("Cloud")
    table.add_column("Region")
    table.add_column("Resources")
    table.add_column("Autostop")
    table.add_column("Head IP")

    for c in clusters:
        status_style = "green" if c.status == "UP" else "yellow"
        if c.autostop_minutes is not None:
            mode = "down" if c.to_down else "stop"
            autostop = f"{c.autostop_minutes}m ({mode})"
        else:
            autostop = "-"
        table.add_row(
            c.name,
            f"[{status_style}]{c.status}[/{status_style}]",
            c.cloud or "-",
            c.region or "-",
            c.resources or c.accelerators or "-",
            autostop,
            c.head_ip or "-",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Phase 0: Doctor, Cluster Lifecycle, Smoke
# ---------------------------------------------------------------------------


@app.command()
def doctor(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Optional cluster config YAML.")
    ] = None,
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider override (skypilot|modal|gcp-windows).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Check local gcloud, active GCP project, SkyPilot credentials, and L4 GPU quota."""

    spec = _resolve_config(config)
    provider = get_provider(provider_name or spec.provider)
    report = provider.check(project=spec.project)

    if as_json:
        typer.echo(json.dumps({"ok": report.ok, **report.model_dump(mode="json")}, indent=2))
    else:
        table = Table(title="vg-infra doctor")
        table.add_column("Check", style="bold")
        table.add_column("Status")
        table.add_column("Detail")
        for item in report.checks:
            status_cell = "[green]PASS[/green]" if item.ok else "[red]FAIL[/red]"
            detail = item.detail
            if not item.ok and item.fix:
                detail = f"{detail}\n[dim]fix: {item.fix}[/dim]"
            table.add_row(item.name, status_cell, detail)
        console.print(table)

    if not report.ok:
        raise typer.Exit(1)


@app.command()
def up(
    name: Annotated[str | None, typer.Option("--name", "-n", help="Cluster name override.")] = None,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Cluster YAML config path.")
    ] = None,
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider override (skypilot|modal|gcp-windows).")
    ] = None,
    spot: Annotated[bool | None, typer.Option("--spot/--on-demand", help="Override spot mode.")] = None,
    baked: Annotated[
        bool,
        typer.Option("--baked", help="Boot from the latest baked GCE image and skip full setup."),
    ] = False,
    no_setup: Annotated[
        bool, typer.Option("--no-setup", help="Skip bootstrap setup on launch.")
    ] = False,
    port: Annotated[
        list[int] | None,
        typer.Option("--port", help="Modal encrypted tunnel port(s) to expose (default: 8765)."),
    ] = None,
    volume: Annotated[
        str | None,
        typer.Option("--volume", help="Modal persistent Volume name mounted at /mnt/vidyagym."),
    ] = None,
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
    if baked:
        img = latest_baked_image(project=spec.project, family=spec.baked_image_family)
        if img is None:
            console.print(
                f"[red]No READY baked image found in family {spec.baked_image_family!r}. "
                "Run `vg-infra image build` first.[/red]"
            )
            raise typer.Exit(1)
        console.print(f"[dim]Using baked image: {img.image_id}[/dim]")
        updates["image_id"] = img.image_id
        no_setup = True
    if updates:
        spec = spec.model_copy(update=updates)

    provider = get_provider(spec.provider)
    console.print(
        f"[bold]Launching cluster[/bold] [cyan]{spec.name}[/cyan] "
        f"({spec.provider}/{spec.infra}, {spec.accelerators}, spot={spec.use_spot}, "
        f"autostop={spec.autostop.idle_minutes}m {'down' if spec.autostop.down else 'stop'})"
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
    name: Annotated[str | None, typer.Argument(help="Optional cluster name.")] = None,
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh/--no-refresh", help="Query cloud provider for fresh state.")
    ] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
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
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation prompt.")] = False,
) -> None:
    """Terminate a GPU cluster and delete its VM/disk."""

    if not yes:
        typer.confirm(f"Terminate cluster {name!r}?", abort=True)
    provider = get_provider(provider_name, cluster_name=name)
    provider.down(name)
    console.print(f"[green]Terminated cluster {name!r}.[/green]")


@app.command()
def ssh(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    command: Annotated[
        list[str] | None, typer.Argument(help="Optional remote command to execute.")
    ] = None,
) -> None:
    """Open an interactive SSH shell on a cluster (or run a command)."""

    provider = get_provider()
    target = provider.ssh_target(name)
    cmd = ["ssh", target]
    if command:
        cmd.extend(command)
    res = subprocess.run(cmd, check=False)
    raise typer.Exit(res.returncode)


@app.command()
def autostop(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    idle_minutes: Annotated[int, typer.Option("--idle-minutes", "-i", min=1)] = 30,
    down_on_idle: Annotated[
        bool, typer.Option("--down/--stop-only", help="Terminate VM on idle (recommended).")
    ] = True,
) -> None:
    """Update a cluster's autostop policy."""

    provider = get_provider()
    provider.set_autostop(name, idle_minutes, down=down_on_idle)
    mode = "terminate (--down)" if down_on_idle else "stop"
    console.print(f"[green]Updated {name!r} autostop: {idle_minutes}m -> {mode}.[/green]")


@app.command()
def smoke(
    name: Annotated[str, typer.Argument(help="Cluster name to verify.")],
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON summary.")] = False,
) -> None:
    """Run the end-to-end GPU, Xorg, Vulkan, Capture, Proton/Wine+DXVK, and doctor smoke suite."""

    provider = get_provider(provider_name, cluster_name=name)
    result = provider.launch_job(
        name,
        "bash smoke.sh",
        workdir=scripts_dir(),
        capture_output=True,
    )
    summary = _parse_smoke_json(result.output)

    if as_json:
        payload = summary or {"ok": result.ok, "exit_code": result.exit_code, "checks": []}
        typer.echo(json.dumps(payload, indent=2))
    elif summary is not None:
        table = Table(title=f"vg-infra smoke ({name})")
        table.add_column("Check", style="bold")
        table.add_column("Status")
        table.add_column("Detail")
        for item in summary.get("checks", []):
            ok = bool(item.get("ok"))
            status_cell = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            table.add_row(str(item.get("name")), status_cell, str(item.get("detail", "")))
        console.print(table)

    passed = result.ok and (summary is None or bool(summary.get("ok")))
    if not passed:
        raise typer.Exit(1)


@app.command()
def render(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Cluster YAML config path.")
    ] = None,
    name: Annotated[str | None, typer.Option("--name", "-n", help="Cluster name override.")] = None,
) -> None:
    """Print the rendered SkyPilot task YAML for a cluster config (dry-run inspection)."""

    spec = _resolve_config(config)
    if name is not None:
        spec = spec.model_copy(update={"name": name})
    typer.echo(render_yaml(spec), nl=False)


# ---------------------------------------------------------------------------
# Phase 1: Mode A (`serve`), Mode B (`run`), and `steam`
# ---------------------------------------------------------------------------


@app.command(context_settings={"allow_extra_args": True})
def serve(
    name: Annotated[str, typer.Argument(help="Cluster name hosting games.")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help="Local VidyaGym workspace.")],
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    port: Annotated[int, typer.Option("--port", help="Remote HostServer port.")] = 8765,
    local_port: Annotated[
        int | None, typer.Option("--local-port", help="Local tunneled HostServer port.")
    ] = None,
    bridge_port: Annotated[
        list[int] | None,
        typer.Option("--bridge-port", "-b", help="Additional bridge port(s) to forward."),
    ] = None,
    no_sync: Annotated[
        bool, typer.Option("--no-sync", help="Skip rsyncing workspace before starting HostServer.")
    ] = False,
    command: Annotated[
        list[str] | None,
        typer.Argument(help="Optional local command to run with VIDYAGYM_HOST_* env vars injected."),
    ] = None,
) -> None:
    """Mode A: Expose remote GPU host as a VidyaGym RemoteHost over SSH or Modal TLS tunnel."""

    provider = get_provider(provider_name, cluster_name=name)
    with start_remote_host_session(
        provider,
        name,
        workspace,
        remote_host_port=port,
        local_host_port=local_port,
        extra_bridge_ports=bridge_port or (),
        sync=not no_sync,
    ) as session:
        if command:
            rc = run_local_with_remote_host(session, command)
            raise typer.Exit(rc)

        table = Table(title=f"VidyaGym RemoteHost Tunnel ({name})")
        table.add_column("Role", style="bold")
        table.add_column("Forward")
        for fwd in session.forwards:
            table.add_row(fwd.label or "tcp", fwd.ssh_spec())
        console.print(table)
        pkgs = session.packages.get("packages") or {}
        console.print(f"[bold]Packages:[/bold] {', '.join(pkgs) or '(none)'}")
        console.print("\n[bold green]Run in another shell:[/bold green]")
        typer.echo(session.export_shell_snippet())
        console.print("\n[dim]Press Ctrl-C to stop the tunnel and remote HostServer.[/dim]")

        stop = False

        def _stop(_sig: int, _frame: Any) -> None:
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        while not stop and session.tunnel.is_alive():
            time.sleep(0.5)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(
    name: Annotated[str, typer.Argument(help="Cluster name.")],
    command: Annotated[list[str], typer.Argument(help="Command to execute on the VM (after `--`).")],
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Optional local workspace to sync up/down.")
    ] = None,
    sync_evidence: Annotated[
        bool, typer.Option("--sync-evidence/--no-sync-evidence", help="Pull evidence/ dirs back.")
    ] = True,
) -> None:
    """Mode B: Run a `vidyagym` command directly on the remote GPU host."""

    provider = get_provider(provider_name, cluster_name=name)
    result, pulled = run_remote_job(
        provider,
        name,
        command,
        workspace=workspace,
        sync_evidence=sync_evidence,
    )
    if pulled:
        console.print(
            "[green]Synced evidence back:[/green] " + ", ".join(str(p) for p in pulled)
        )
    if not result.ok:
        raise typer.Exit(result.exit_code or 1)


@steam_app.command("login")
def steam_login_cmd(
    username: Annotated[str | None, typer.Option("--username", "-u", help="Optional Steam username.")] = None,
    qr: Annotated[bool, typer.Option("--qr/--password", help="Use Steam Guard mobile QR login.")] = True,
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
        console.print(
            f"[green]Logged in[/green] (user={st.username or 'unknown'}, "
            f"path={st.config_path}, perms_ok={st.permissions_ok})"
        )
    else:
        console.print("[yellow]Not logged in.[/yellow] Run `vg-infra steam login`.")


@steam_app.command("logout")
def steam_logout_cmd() -> None:
    """Delete locally stored Steam login tokens."""

    SteamAuthStore().logout()
    console.print("[green]Removed local Steam token directory.[/green]")


@steam_app.command("fetch")
def steam_fetch_cmd(
    cluster: Annotated[str, typer.Argument(help="Target cluster name.")],
    app_id: Annotated[int, typer.Option("--app-id", help="Steam App ID to fetch.")],
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    os_name: Annotated[Literal["linux", "windows"], typer.Option("--os", help="Depot OS.")] = "linux",
    install_name: Annotated[
        str | None, typer.Option("--install-name", help="Folder name under steamapps/common/.")
    ] = None,
    branch: Annotated[str, typer.Option("--branch", help="Steam depot branch.")] = "public",
    pubfile: Annotated[
        int | None, typer.Option("--pubfile", help="Steam Workshop PublishedFileId to fetch.")
    ] = None,
    bucket: Annotated[
        str | None, typer.Option("--bucket", help="Optional private GCS bucket for depot caching.")
    ] = None,
) -> None:
    """Fetch an owned Steam game or Workshop item onto `cluster`."""

    provider = get_provider(provider_name, cluster_name=cluster)
    res = fetch_steam_game(
        provider,
        cluster,
        app_id,
        os_name=os_name,
        install_name=install_name,
        branch=branch,
        pubfile=pubfile,
        gcs_bucket=bucket,
    )
    label = f"app {res.app_id} pubfile {pubfile}" if pubfile is not None else f"app {res.app_id}"
    console.print(
        f"[green]Fetched Steam {label}[/green] ({res.os_name}/{res.branch}) "
        f"-> {res.install_dir} [dim](source={res.source}, cached_to_gcs={res.cached_to_gcs})[/dim]"
    )


@steam_app.command("sync-offline")
def steam_sync_offline_cmd(
    cluster: Annotated[str, typer.Argument(help="Target cluster or Modal sandbox name.")],
    provider_name: Annotated[
        str | None, typer.Option("--provider", help="Provider name (auto-detected if omitted).")
    ] = None,
    steam_dir: Annotated[
        Path | None, typer.Option("--steam-dir", help="Local Steam directory override.")
    ] = None,
    install_client: Annotated[
        bool,
        typer.Option("--install-client/--no-install-client", help="Install 64-bit steamrt64 client if absent."),
    ] = True,
    start_steam: Annotated[
        bool,
        typer.Option("--start/--no-start", help="Launch Steam in Offline Mode after syncing."),
    ] = True,
) -> None:
    """Sync local Steam Offline Mode credentials/cache onto `cluster` and boot 64-bit Steam offline."""

    provider = get_provider(provider_name, cluster_name=cluster)
    res = sync_steam_offline(
        provider,
        cluster,
        local_steam_dir=steam_dir,
        install_client=install_client,
        start_steam=start_steam,
    )
    status_str = "[green]offline ready[/green]" if res.offline_ready else "[yellow]synced (not verified running)[/yellow]"
    console.print(
        f"Synced Steam Offline Mode for [bold]{res.account_name}[/bold] ({res.steam_id64}): "
        f"{status_str} [dim]({len(res.uploaded_files)} files)[/dim]"
    )


# ---------------------------------------------------------------------------
# Phase 2: Private Baked GCE Images
# ---------------------------------------------------------------------------


@image_app.command("build")
def image_build_cmd(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Cluster YAML config to bake.")
    ] = None,
    name: Annotated[str | None, typer.Option("--name", "-n", help="Explicit GCE image name.")] = None,
    family: Annotated[
        str | None, typer.Option("--family", help="GCE image family name.")
    ] = None,
    project: Annotated[str | None, typer.Option("--project", help="GCP project override.")] = None,
    warm_steamrt: Annotated[
        bool, typer.Option("--warm-steamrt/--no-warm-steamrt", help="Pre-download steamrt4.")
    ] = True,
    keep_builder_vm: Annotated[
        bool, typer.Option("--keep-builder-vm", help="Keep temporary builder VM for debugging.")
    ] = False,
) -> None:
    """Provision, sanitize, and snapshot a private GCE image for ~60s future boots."""

    spec = _resolve_config(config)
    provider = get_provider(spec.provider)
    img = bake_gcp_image(
        provider,
        spec,
        image_name=name,
        family=family,
        project=project,
        warm_steamrt=warm_steamrt,
        keep_builder_vm=keep_builder_vm,
    )
    console.print(f"[green]Baked private image:[/green] [bold]{img.image_id}[/bold]")


@image_app.command("list")
def image_list_cmd(
    family: Annotated[str, typer.Option("--family", help="GCE image family.")] = DEFAULT_BAKED_IMAGE_FAMILY,
    project: Annotated[str | None, typer.Option("--project", help="GCP project override.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List private baked VidyaGym GCE images."""

    images = list_baked_images(project=project, family=family)
    if as_json:
        typer.echo(json.dumps([i.model_dump(mode="json") for i in images], indent=2))
        return
    if not images:
        console.print(f"[dim]No baked images found in family {family!r}.[/dim]")
        return
    table = Table(title=f"Baked Images ({family})")
    table.add_column("Name", style="bold cyan")
    table.add_column("Status")
    table.add_column("Size (GB)")
    table.add_column("Created")
    table.add_column("Image ID")
    for img in images:
        table.add_row(
            img.name,
            img.status,
            str(img.disk_size_gb or "-"),
            img.created_at or "-",
            img.image_id,
        )
    console.print(table)


@image_app.command("latest")
def image_latest_cmd(
    family: Annotated[str, typer.Option("--family", help="GCE image family.")] = DEFAULT_BAKED_IMAGE_FAMILY,
    project: Annotated[str | None, typer.Option("--project", help="GCP project override.")] = None,
) -> None:
    """Print the latest READY baked GCE image path."""

    img = latest_baked_image(project=project, family=family)
    if img is None:
        console.print(f"[yellow]No READY baked image found in family {family!r}.[/yellow]")
        raise typer.Exit(1)
    typer.echo(img.image_id)


# ---------------------------------------------------------------------------
# Phase 3: Multi-Instance GPU Pools & Multi-VM Spot Fleets
# ---------------------------------------------------------------------------


@fleet_app.command("pool-up")
def fleet_pool_up(
    cluster: Annotated[str, typer.Argument(help="Target GPU cluster name.")],
    command_template: Annotated[
        str,
        typer.Option(
            "--cmd",
            help="Command template per slot (supports {slot}, {display}, {port}, {wine_prefix}, {state_dir}).",
        ),
    ],
    pool_name: Annotated[str, typer.Option("--pool", help="Pool identifier.")] = "default",
    instances: Annotated[int, typer.Option("--instances", "-n", min=1, max=16)] = 2,
    base_display: Annotated[int, typer.Option("--base-display", min=0)] = 0,
    base_port: Annotated[int, typer.Option("--base-port", min=1024)] = 7800,
    workdir: Annotated[str | None, typer.Option("--workdir", help="Remote working directory.")] = None,
    max_restarts: Annotated[int, typer.Option("--max-restarts", min=0)] = 3,
) -> None:
    """Start `N` isolated game/env instances on a single GPU VM with auto-restart."""

    provider = get_provider()
    pool_spec = GpuPoolSpec(
        pool_name=pool_name,
        instances=instances,
        base_display=base_display,
        base_port=base_port,
        command_template=command_template,
        workdir=workdir,
        max_restarts=max_restarts,
    )
    st = start_gpu_pool(provider, cluster, pool_spec)
    console.print(
        f"[green]Started GPU pool {st.pool_name!r}[/green] on {cluster!r} "
        f"(supervisor_pid={st.supervisor_pid}, slots={len(st.slots)})"
    )


@fleet_app.command("pool-status")
def fleet_pool_status(
    cluster: Annotated[str, typer.Argument(help="Target GPU cluster name.")],
    pool_name: Annotated[str, typer.Option("--pool", help="Pool identifier.")] = "default",
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Show health & restart counts of a multi-instance GPU pool."""

    provider = get_provider()
    st = gpu_pool_status(provider, cluster, pool_name)
    if as_json:
        typer.echo(st.model_dump_json(indent=2))
        return
    table = Table(title=f"GPU Pool {st.pool_name!r} on {cluster} (running={st.running})")
    table.add_column("Slot")
    table.add_column("Display")
    table.add_column("Port")
    table.add_column("PID")
    table.add_column("Alive")
    table.add_column("Port Open")
    table.add_column("Restarts")
    for s in st.slots:
        table.add_row(
            str(s.index),
            s.display,
            str(s.bridge_port),
            str(s.pid or "-"),
            "[green]yes[/green]" if s.alive else "[red]no[/red]",
            "yes" if s.port_open else "no",
            str(s.restarts),
        )
    console.print(table)


@fleet_app.command("pool-stop")
def fleet_pool_stop(
    cluster: Annotated[str, typer.Argument(help="Target GPU cluster name.")],
    pool_name: Annotated[str, typer.Option("--pool", help="Pool identifier.")] = "default",
) -> None:
    """Stop a multi-instance GPU pool supervisor and all slot processes."""

    provider = get_provider()
    stop_gpu_pool(provider, cluster, pool_name)
    console.print(f"[green]Stopped GPU pool {pool_name!r} on {cluster!r}.[/green]")


@fleet_app.command("launch")
def fleet_launch(
    name: Annotated[str, typer.Option("--name", "-n", help="Managed rollout fleet name.")],
    command: Annotated[str, typer.Option("--cmd", help="Command to run on each spot worker.")],
    workers: Annotated[int, typer.Option("--workers", "-w", min=1)] = 2,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Cluster YAML config (defaults to spot).")
    ] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", help="Local workspace synced to every worker.")
    ] = None,
    gcs_output: Annotated[
        str | None, typer.Option("--gcs-output", help="Optional gs://bucket/prefix for evidence sync.")
    ] = None,
    baked: Annotated[
        bool, typer.Option("--baked", help="Use latest baked GCE image for fast spot recovery.")
    ] = False,
) -> None:
    """Fan out parallel spot GPU workers using SkyPilot Managed Jobs (auto preemption recovery)."""

    cfg_path = config or _bundled_config("gcp-l4-spot.yaml")
    cluster_spec = _resolve_config(cfg_path)
    if baked:
        img = latest_baked_image(project=cluster_spec.project, family=cluster_spec.baked_image_family)
        if img is None:
            console.print(f"[red]No READY baked image found in {cluster_spec.baked_image_family!r}.[/red]")
            raise typer.Exit(1)
        cluster_spec = cluster_spec.model_copy(update={"image_id": img.image_id})

    fleet_spec = ManagedFleetSpec(
        name=name,
        command=command,
        num_workers=workers,
        workspace=workspace,
        gcs_output_uri=gcs_output,
    )
    job_ids = launch_managed_fleet(cluster_spec, fleet_spec, use_baked_image=baked)
    console.print(
        f"[green]Submitted {len(job_ids)} managed spot job(s):[/green] "
        + ", ".join(str(j) for j in job_ids)
    )


@fleet_app.command("queue")
def fleet_queue(
    skip_finished: Annotated[bool, typer.Option("--active-only", help="Hide finished jobs.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List SkyPilot managed rollout jobs."""

    jobs = managed_fleet_queue(refresh=True, skip_finished=skip_finished)
    if as_json:
        typer.echo(json.dumps([j.model_dump(mode="json") for j in jobs], indent=2))
        return
    if not jobs:
        console.print("[dim]No managed fleet jobs.[/dim]")
        return
    table = Table(title="Managed Rollout Fleet")
    table.add_column("Job ID", style="bold cyan")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Recoveries")
    table.add_column("Resources")
    for j in jobs:
        table.add_row(
            str(j.job_id or "-"),
            j.name,
            j.status,
            str(j.recoveries),
            j.resources or "-",
        )
    console.print(table)


@fleet_app.command("cancel")
def fleet_cancel(
    name: Annotated[str | None, typer.Option("--name", "-n", help="Managed job name.")] = None,
    job_id: Annotated[list[int] | None, typer.Option("--job-id", help="Managed job ID(s).")] = None,
    cancel_all: Annotated[bool, typer.Option("--all", help="Cancel all managed jobs.")] = False,
) -> None:
    """Cancel managed fleet jobs."""

    if not name and not job_id and not cancel_all:
        raise typer.BadParameter("Provide --name, --job-id, or --all.")
    cancel_managed_fleet(name=name, job_ids=job_id, cancel_all=cancel_all)
    console.print("[green]Cancellation submitted.[/green]")


def main() -> None:
    app()
