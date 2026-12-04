"""Unattended Steam game fetching onto remote VMs + private GCS depot cache."""

from __future__ import annotations

import json
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.config import SteamConfig
from vidyagym.deploy.providers.base import ClusterProvider, ProviderError
from vidyagym.deploy.steam.auth import (
    DEFAULT_DEPOT_DOWNLOADER_VERSION,
    SteamAuthError,
    SteamAuthStore,
    depot_downloader_url,
)

REMOTE_STEAM_ROOT = "~/.local/share/Steam"
REMOTE_STEAMAPPS_DIR = f"{REMOTE_STEAM_ROOT}/steamapps"
REMOTE_STEAM_COMMON_DIR = f"{REMOTE_STEAMAPPS_DIR}/common"
REMOTE_STEAM_WORKSHOP_DIR = f"{REMOTE_STEAMAPPS_DIR}/workshop/content"


def _quote_remote_path(path: str) -> str:
    """Safely quote a remote shell path while preserving leading `~/` expansion."""

    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return f'"$HOME"/{shlex.quote(path[2:])}'
    return shlex.quote(path)


class SteamFetchError(RuntimeError):
    """Raised when downloading or syncing a Steam game onto a remote VM fails."""


def render_appmanifest_acf(
    app_id: int,
    install_dir: str,
    name: str,
    *,
    build_id: str = "0",
) -> str:
    """Render a minimal Valve KeyValues `appmanifest_<app_id>.acf` for `vidyagym` discovery."""

    safe_name = name.replace('"', "")
    safe_dir = install_dir.replace('"', "")
    return (
        '"AppState"\n'
        "{\n"
        f'\t"appid"\t\t"{app_id}"\n'
        '\t"Universe"\t\t"1"\n'
        f'\t"name"\t\t"{safe_name}"\n'
        '\t"StateFlags"\t\t"4"\n'
        f'\t"installdir"\t\t"{safe_dir}"\n'
        f'\t"buildid"\t\t"{build_id}"\n'
        "}\n"
    )


def render_libraryfolders_vdf(steam_root_abs: str, app_ids: list[int]) -> str:
    """Render a minimal `libraryfolders.vdf` registering `steam_root_abs` and `app_ids`."""

    apps_lines = "\n".join(f'\t\t\t"{aid}"\t\t"0"' for aid in sorted(set(app_ids)))
    return (
        '"libraryfolders"\n'
        "{\n"
        '\t"0"\n'
        "\t{\n"
        f'\t\t"path"\t\t"{steam_root_abs}"\n'
        '\t\t"label"\t\t""\n'
        '\t\t"apps"\n'
        "\t\t{\n"
        f"{apps_lines}\n"
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


class SteamCache:
    """Private GCS bucket cache for Steam depots (uniform bucket-level access, no public IAM)."""

    def __init__(self, bucket_name: str, *, project: str | None = None, client: Any | None = None) -> None:
        self.bucket_name = bucket_name.removeprefix("gs://").strip("/")
        self.project = project
        self._client = client

    def _gcs(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import storage
        except ImportError as exc:
            raise SteamFetchError(
                "google-cloud-storage is required for GCS Steam caching (`uv sync --extra gcp`)."
            ) from exc
        self._client = storage.Client(project=self.project)
        return self._client

    @staticmethod
    def archive_blob_name(app_id: int, os_name: str, branch: str = "public") -> str:
        return f"steam-cache/{app_id}/{os_name}/{branch}/depot.tar.zst"

    @staticmethod
    def manifest_blob_name(app_id: int, os_name: str, branch: str = "public") -> str:
        return f"steam-cache/{app_id}/{os_name}/{branch}/manifest.json"

    def ensure_private_bucket(self, *, location: str = "US") -> None:
        """Create or verify the cache bucket with strict private guardrails."""

        client = self._gcs()
        bucket = client.lookup_bucket(self.bucket_name)
        if bucket is None:
            bucket = client.bucket(self.bucket_name)
            bucket.iam_configuration.uniform_bucket_level_access_enabled = True
            bucket.iam_configuration.public_access_prevention = "enforced"
            client.create_bucket(bucket, location=location)
            return

        # Verify existing bucket is strictly private
        changed = False
        if not bucket.iam_configuration.uniform_bucket_level_access_enabled:
            bucket.iam_configuration.uniform_bucket_level_access_enabled = True
            changed = True
        if bucket.iam_configuration.public_access_prevention != "enforced":
            bucket.iam_configuration.public_access_prevention = "enforced"
            changed = True
        if changed:
            bucket.patch()

        policy = bucket.get_iam_policy(requested_policy_version=3)
        for binding in policy.bindings:
            members = set(binding.get("members", []))
            if members & {"allUsers", "allAuthenticatedUsers"}:
                raise SteamFetchError(
                    f"Refusing to use GCS bucket gs://{self.bucket_name}: public IAM binding detected. "
                    "Remove allUsers/allAuthenticatedUsers before caching retail game files."
                )

    def has_cached_depot(self, app_id: int, os_name: str, branch: str = "public") -> bool:
        client = self._gcs()
        bucket = client.bucket(self.bucket_name)
        blob = bucket.blob(self.archive_blob_name(app_id, os_name, branch))
        return bool(blob.exists())

    def read_manifest(self, app_id: int, os_name: str, branch: str = "public") -> dict[str, Any] | None:
        client = self._gcs()
        bucket = client.bucket(self.bucket_name)
        blob = bucket.blob(self.manifest_blob_name(app_id, os_name, branch))
        if not blob.exists():
            return None
        return json.loads(blob.download_as_text(encoding="utf-8"))

    def gs_archive_uri(self, app_id: int, os_name: str, branch: str = "public") -> str:
        return f"gs://{self.bucket_name}/{self.archive_blob_name(app_id, os_name, branch)}"

    def gs_manifest_uri(self, app_id: int, os_name: str, branch: str = "public") -> str:
        return f"gs://{self.bucket_name}/{self.manifest_blob_name(app_id, os_name, branch)}"


@dataclass(frozen=True)
class SteamFetchResult:
    """Outcome of fetching a Steam app onto a remote GPU cluster."""

    app_id: int
    os_name: str
    branch: str
    install_dir: str
    source: Literal["gcs_cache", "depot_downloader"]
    cached_to_gcs: bool = False


def _ensure_remote_depot_downloader_script(version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION) -> str:
    url = depot_downloader_url(version, system="linux", machine="x86_64")
    return "\n".join(
        [
            "set -euo pipefail",
            f'DD_DIR="$HOME/.vidyagym-infra/bin/depotdownloader-{version}"',
            'if [ ! -x "$DD_DIR/DepotDownloader" ]; then',
            '  mkdir -p "$DD_DIR"',
            '  if ! command -v unzip >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y --no-install-recommends unzip; fi',
            '  tmp_zip=$(mktemp /tmp/dd-XXXXXX.zip)',
            f'  curl -fsSL {shlex.quote(url)} -o "$tmp_zip"',
            '  unzip -qo "$tmp_zip" -d "$DD_DIR"',
            '  rm -f "$tmp_zip"',
            '  chmod +x "$DD_DIR/DepotDownloader"',
            "fi",
        ]
    )


def _register_remote_steam_manifest(
    provider: ClusterProvider,
    cluster: str,
    app_id: int,
    install_name: str,
) -> None:
    """Write `appmanifest_<app_id>.acf` and update `libraryfolders.vdf` on the VM."""

    home_res = provider.exec(cluster, "printf '%s' \"$HOME\"")
    if not home_res.ok or not home_res.stdout.strip():
        raise SteamFetchError(f"Could not resolve remote $HOME on {cluster!r}: {home_res.stderr}")
    remote_home = home_res.stdout.strip()
    steam_root_abs = f"{remote_home}/.local/share/Steam"

    acf_text = render_appmanifest_acf(app_id, install_name, install_name)
    # Discover any already-registered app IDs on the VM so we preserve them in libraryfolders.vdf
    existing_res = provider.exec(
        cluster,
        f"ls {REMOTE_STEAMAPPS_DIR}/appmanifest_*.acf 2>/dev/null | sed -E 's/.*appmanifest_([0-9]+)\\.acf/\\1/' || true",
    )
    app_ids = [app_id]
    for line in existing_res.stdout.splitlines():
        if line.strip().isdigit():
            app_ids.append(int(line.strip()))
    vdf_text = render_libraryfolders_vdf(steam_root_abs, app_ids)

    with tempfile.TemporaryDirectory(prefix="vg-steam-meta-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / f"appmanifest_{app_id}.acf").write_text(acf_text, encoding="utf-8")
        (tmp_path / "libraryfolders.vdf").write_text(vdf_text, encoding="utf-8")
        provider.exec(cluster, f"mkdir -p {REMOTE_STEAMAPPS_DIR}")
        provider.rsync(
            cluster,
            str(tmp_path / f"appmanifest_{app_id}.acf"),
            f"{REMOTE_STEAMAPPS_DIR}/appmanifest_{app_id}.acf",
            direction="up",
        )
        provider.rsync(
            cluster,
            str(tmp_path / "libraryfolders.vdf"),
            f"{REMOTE_STEAMAPPS_DIR}/libraryfolders.vdf",
            direction="up",
        )


def fetch_steam_game(
    provider: ClusterProvider,
    cluster: str,
    app_id: int,
    *,
    os_name: Literal["linux", "windows"] = "linux",
    install_name: str | None = None,
    branch: str = "public",
    pubfile: int | None = None,
    gcs_bucket: str | None = None,
    project: str | None = None,
    steam_config: SteamConfig | None = None,
    auth_store: SteamAuthStore | None = None,
) -> SteamFetchResult:
    """Fetch an owned Steam game or Workshop item onto `cluster` (via GCS cache or DepotDownloader).

    Security guardrail: Steam tokens are transferred transiently to a `0700` temp directory on
    the VM and unconditionally deleted immediately after DepotDownloader finishes.
    """

    cfg = steam_config or SteamConfig()
    store = auth_store or SteamAuthStore(cfg.auth_dir)
    bucket_name = None if pubfile is not None else (gcs_bucket or cfg.gcs_cache_bucket)
    dir_name = install_name or (str(pubfile) if pubfile is not None else f"app_{app_id}")
    remote_install_dir = (
        f"{REMOTE_STEAM_WORKSHOP_DIR}/{app_id}/{pubfile}"
        if (pubfile is not None and install_name is None)
        else f"{REMOTE_STEAM_COMMON_DIR}/{dir_name}"
    )

    cache: SteamCache | None = None
    if bucket_name:
        cache = SteamCache(bucket_name, project=project)
        cache.ensure_private_bucket()

    # Fast path: pull from private GCS cache at GCE-to-GCS line rate
    if cache is not None and cache.has_cached_depot(app_id, os_name, branch):
        meta = cache.read_manifest(app_id, os_name, branch) or {}
        dir_name = install_name or str(meta.get("install_name") or dir_name)
        remote_install_dir = f"{REMOTE_STEAM_COMMON_DIR}/{dir_name}"
        blob_name = cache.archive_blob_name(app_id, os_name, branch)
        pull_script = "\n".join(
            [
                "set -euo pipefail",
                "if ! command -v zstd >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y --no-install-recommends zstd; fi",
                f"mkdir -p {_quote_remote_path(remote_install_dir)}",
                'tmp_arc=$(mktemp /tmp/vg-steam-XXXXXX.tar.zst)',
                'trap \'rm -f "$tmp_arc"\' EXIT',
                (
                    "~/vidyagym-venv/bin/python -c "
                    + shlex.quote(
                        "from google.cloud import storage; "
                        f"storage.Client().bucket({cache.bucket_name!r}).blob({blob_name!r}).download_to_filename('$tmp_arc')"
                    )
                    + " || gcloud storage cp "
                    + shlex.quote(cache.gs_archive_uri(app_id, os_name, branch))
                    + ' "$tmp_arc"'
                ),
                f'tar --zstd -xf "$tmp_arc" -C {_quote_remote_path(remote_install_dir)}',
            ]
        )
        job = provider.launch_job(cluster, pull_script)
        if not job.ok:
            raise SteamFetchError(f"Failed to pull Steam app {app_id} from GCS cache (exit {job.exit_code})")
        _register_remote_steam_manifest(provider, cluster, app_id, dir_name)
        return SteamFetchResult(
            app_id=app_id,
            os_name=os_name,
            branch=branch,
            install_dir=remote_install_dir,
            source="gcs_cache",
            cached_to_gcs=False,
        )

    # Otherwise download via DepotDownloader using transient revocable token
    status = store.status()
    if not status.logged_in:
        raise SteamAuthError(
            f"No local Steam token found at {status.config_path}. "
            "Run `vidyagym steam login` (or `vg-infra steam login`) first."
        )

    # 1. Install DepotDownloader linux-x64 on VM if needed
    dd_setup = provider.exec(cluster, _ensure_remote_depot_downloader_script(cfg.depot_downloader_version))
    if not dd_setup.ok:
        raise SteamFetchError(f"Failed to install DepotDownloader on {cluster!r}: {dd_setup.stderr}")

    # 2. Create transient 0700 token directory on VM and ALWAYS delete it in finally
    mk_res = provider.exec(cluster, "d=$(mktemp -d /tmp/vg-steam-tok-XXXXXX) && chmod 700 \"$d\" && printf '%s' \"$d\"")
    if not mk_res.ok or not mk_res.stdout.strip():
        raise SteamFetchError(f"Failed to create transient token dir on {cluster!r}: {mk_res.stderr}")
    remote_tok_dir = mk_res.stdout.strip()

    try:
        provider.rsync(
            cluster,
            str(status.config_path),
            f"{remote_tok_dir}/account.config",
            direction="up",
        )
        provider.exec(cluster, f"chmod 600 {shlex.quote(remote_tok_dir)}/account.config")

        import os

        login_id = int.from_bytes(os.urandom(4), "big") or 1
        dd_bin = f"$HOME/.vidyagym-infra/bin/depotdownloader-{cfg.depot_downloader_version}/DepotDownloader"
        user_flag = f"-username {shlex.quote(status.username)}" if status.username else ""
        q_tok = shlex.quote(remote_tok_dir)
        q_install = _quote_remote_path(remote_install_dir)
        fetch_script = "\n".join(
            [
                "set -euo pipefail",
                f"mkdir -p {q_install}",
                f"export XDG_CONFIG_HOME={q_tok} XDG_DATA_HOME={q_tok}",
                f"cd {q_tok}",
                # Trigger .NET IsolatedStorage to create the assembly's exact AssemFiles dir,
                # then place our transient account.config into it.
                f"{dd_bin} -V >/dev/null 2>&1 || true",
                (
                    f'ASSEM_DIR=$(find {q_tok}/IsolatedStorage "$HOME/.local/share/IsolatedStorage" '
                    f'-maxdepth 5 -type d -name AssemFiles 2>/dev/null | head -n 1 || true)'
                ),
                'if [ -n "$ASSEM_DIR" ]; then cp ' + q_tok + '/account.config "$ASSEM_DIR/account.config" && chmod 600 "$ASSEM_DIR/account.config"; fi',
                (
                    f"{dd_bin} -app {app_id} -pubfile {pubfile} "
                    f"-loginid {login_id} {user_flag} "
                    f"-remember-password -dir {q_install}"
                    if pubfile is not None
                    else (
                        f"{dd_bin} -app {app_id} -os {shlex.quote(os_name)} "
                        f"-branch {shlex.quote(branch)} -loginid {login_id} {user_flag} "
                        f"-remember-password -dir {q_install}"
                    )
                ),
            ]
        )
        job = provider.launch_job(cluster, fetch_script)
        if not job.ok:
            raise SteamFetchError(
                f"DepotDownloader failed for app {app_id} on {cluster!r} (exit {job.exit_code})"
            )
    finally:
        # Unconditionally wipe transient Steam token from the VM (including any IsolatedStorage copy)
        provider.exec(
            cluster,
            f'rm -rf {shlex.quote(remote_tok_dir)} "$HOME/.local/share/IsolatedStorage"',
        )

    if pubfile is None:
        _register_remote_steam_manifest(provider, cluster, app_id, dir_name)

    # Optional: populate private GCS cache for future ephemeral VMs
    cached_to_gcs = False
    if cache is not None:
        blob_name = cache.archive_blob_name(app_id, os_name, branch)
        manifest_blob = cache.manifest_blob_name(app_id, os_name, branch)
        manifest_payload = json.dumps(
            {"app_id": app_id, "os_name": os_name, "branch": branch, "install_name": dir_name},
            indent=2,
        )
        upload_script = "\n".join(
            [
                "set -euo pipefail",
                "if ! command -v zstd >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y --no-install-recommends zstd; fi",
                'tmp_arc=$(mktemp /tmp/vg-steam-up-XXXXXX.tar.zst)',
                'trap \'rm -f "$tmp_arc"\' EXIT',
                f'tar --zstd -cf "$tmp_arc" -C {_quote_remote_path(remote_install_dir)} .',
                (
                    "gcloud storage cp \"$tmp_arc\" "
                    + shlex.quote(cache.gs_archive_uri(app_id, os_name, branch))
                    + " && printf '%s' "
                    + shlex.quote(manifest_payload)
                    + " | gcloud storage cp - "
                    + shlex.quote(cache.gs_manifest_uri(app_id, os_name, branch))
                ),
            ]
        )
        up_job = provider.launch_job(cluster, upload_script)
        if not up_job.ok:
            raise ProviderError(
                f"Game downloaded to {remote_install_dir}, but failed uploading cache to "
                f"gs://{cache.bucket_name}/{blob_name} (manifest {manifest_blob})"
            )
        cached_to_gcs = True

    return SteamFetchResult(
        app_id=app_id,
        os_name=os_name,
        branch=branch,
        install_dir=remote_install_dir,
        source="depot_downloader",
        cached_to_gcs=cached_to_gcs,
    )
