"""Resolve games by name (Steam Store API) and install owned depots locally via DepotDownloader."""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vidyagym.deploy.config import SteamConfig
from vidyagym.deploy.steam.auth import (
    DEFAULT_DEPOT_DOWNLOADER_VERSION,
    SteamAuthError,
    SteamAuthStore,
    depot_downloader_url,
)
from vidyagym.deploy.steam.fetch import (
    SteamFetchError,
    render_appmanifest_acf,
    render_libraryfolders_vdf,
)

@dataclass(frozen=True)
class ResolvedSteamGame:
    app_id: int
    name: str
    install_dir: str
    os_name: Literal["linux", "windows"]


def _http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "vidyagym/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sanitize_dirname(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    return cleaned or "steam_game"


def resolve_steam_game(
    query: str,
    *,
    os_override: Literal["linux", "windows"] | None = None,
    install_name: str | None = None,
) -> ResolvedSteamGame:
    """Resolve any Steam game name or App ID via Steam APIs (`storesearch` + `steamcmd` PICS)."""
    raw = query.strip()
    if not raw:
        raise ValueError("Game name or Steam App ID cannot be empty.")

    app_id: int | None = int(raw) if raw.isdigit() else None
    store_name: str | None = None

    if app_id is None:
        q = urllib.parse.quote_plus(raw)
        data = _http_get_json(f"https://store.steampowered.com/api/storesearch/?term={q}&l=english&cc=us")
        items = data.get("items") or []
        if not items:
            raise SteamFetchError(f"No Steam game found matching {query!r}.")
        exact = [it for it in items if str(it.get("name", "")).lower() == raw.lower()]
        chosen = exact[0] if exact else items[0]
        app_id = int(chosen["id"])
        store_name = str(chosen.get("name") or raw)

    # Fetch authoritative PICS metadata (`config.installdir`, `common.oslist`, `common.name`)
    pics_dir: str | None = None
    os_name: Literal["linux", "windows"] = os_override or "windows"
    try:
        pics = _http_get_json(f"https://api.steamcmd.net/v1/info/{app_id}")
        app_info = (pics.get("data") or {}).get(str(app_id)) or {}
        common = app_info.get("common") or {}
        config = app_info.get("config") or {}
        if common.get("name") and not store_name:
            store_name = str(common["name"])
        if config.get("installdir"):
            pics_dir = str(config["installdir"])
        if os_override is None and common.get("oslist"):
            os_list = {p.strip().lower() for p in str(common["oslist"]).split(",")}
            os_name = "linux" if "linux" in os_list else "windows"
    except Exception:
        try:
            details = _http_get_json(f"https://store.steampowered.com/api/appdetails?appids={app_id}")
            entry = details.get(str(app_id)) or {}
            info = entry.get("data") if entry.get("success") else None
            if isinstance(info, dict):
                store_name = store_name or str(info.get("name") or f"app_{app_id}")
                if os_override is None:
                    os_name = "linux" if (info.get("platforms") or {}).get("linux") else "windows"
        except Exception:
            pass

    name = store_name or f"app_{app_id}"
    dir_name = install_name or pics_dir or _sanitize_dirname(name)
    return ResolvedSteamGame(app_id=app_id, name=name, install_dir=dir_name, os_name=os_name)


def _ensure_local_depot_downloader(cfg: SteamConfig) -> Path:
    ver = cfg.depot_downloader_version or DEFAULT_DEPOT_DOWNLOADER_VERSION
    dd_dir = cfg.bin_dir / f"depotdownloader-{ver}"
    dd_bin = dd_dir / "DepotDownloader"
    if dd_bin.is_file() and os.access(dd_bin, os.X_OK):
        return dd_bin
    url = depot_downloader_url(ver)
    dd_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dd_dir / "dd.zip"
    urllib.request.urlretrieve(url, zip_path)
    shutil.unpack_archive(str(zip_path), str(dd_dir))
    zip_path.unlink(missing_ok=True)
    dd_bin.chmod(0o755)
    return dd_bin


def _steam_root() -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "Steam"
    return Path.home() / ".local" / "share" / "Steam"


def _ensure_linux_executables(target_dir: Path) -> None:
    """DepotDownloader drops Linux binaries without +x; restore +x on `.sh` and ELF executables."""
    for p in target_dir.rglob("*"):
        if not p.is_file() or p.is_symlink() or os.access(p, os.X_OK):
            continue
        if p.suffix == ".sh":
            p.chmod(p.stat().st_mode | 0o111)
        elif p.suffix == "":
            try:
                with p.open("rb") as fh:
                    if fh.read(4) == b"\x7fELF":
                        p.chmod(p.stat().st_mode | 0o111)
            except OSError:
                continue


def _write_local_manifest(steam_root: Path, app_id: int, install_dir: str, name: str) -> None:
    steamapps = steam_root / "steamapps"
    steamapps.mkdir(parents=True, exist_ok=True)
    (steamapps / f"appmanifest_{app_id}.acf").write_text(
        render_appmanifest_acf(app_id, install_dir, name),
        encoding="utf-8",
    )
    app_ids = [app_id]
    for p in steamapps.glob("appmanifest_*.acf"):
        m = re.match(r"appmanifest_(\d+)\.acf$", p.name)
        if m:
            app_ids.append(int(m.group(1)))
    (steamapps / "libraryfolders.vdf").write_text(
        render_libraryfolders_vdf(str(steam_root), app_ids),
        encoding="utf-8",
    )


def install_local_steam_game(
    query: str,
    *,
    os_name: Literal["linux", "windows"] | None = None,
    install_name: str | None = None,
    branch: str = "public",
    force: bool = False,
    steam_config: SteamConfig | None = None,
) -> dict[str, Any]:
    """Resolve and install an owned Steam game locally (or inside a cloud sandbox)."""
    resolved = resolve_steam_game(query, os_override=os_name, install_name=install_name)
    steam_root = _steam_root()
    target_dir = steam_root / "steamapps" / "common" / resolved.install_dir
    acf_path = steam_root / "steamapps" / f"appmanifest_{resolved.app_id}.acf"

    if not force and acf_path.is_file():
        m = re.search(r'"installdir"\s+"([^"]+)"', acf_path.read_text(encoding="utf-8", errors="ignore"))
        if m:
            existing_dir = steam_root / "steamapps" / "common" / m.group(1)
            if existing_dir.is_dir() and any(existing_dir.iterdir()):
                return {
                    "store": "steam",
                    "app_id": resolved.app_id,
                    "name": resolved.name,
                    "os": resolved.os_name,
                    "install_dir": str(existing_dir),
                    "already_installed": True,
                }

    if not force and target_dir.is_dir() and any(target_dir.iterdir()):
        if not acf_path.is_file():
            _write_local_manifest(steam_root, resolved.app_id, resolved.install_dir, resolved.name)
        return {
            "store": "steam",
            "app_id": resolved.app_id,
            "name": resolved.name,
            "os": resolved.os_name,
            "install_dir": str(target_dir),
            "already_installed": True,
        }

    cfg = steam_config or SteamConfig()
    env_auth = os.environ.get("VIDYAGYM_STEAM_AUTH_DIR")
    auth_dir = Path(env_auth).expanduser() if env_auth else cfg.auth_dir
    store = SteamAuthStore(auth_dir)
    status = store.status()
    if not status.logged_in:
        raise SteamAuthError(
            f"No Steam token found at {status.config_path}. "
            "Run `vidyagym deploy steam login` locally (and pass `--with-steam-auth` to `vidyagym deploy run`)."
        )

    dd_bin = _ensure_local_depot_downloader(cfg)
    target_dir.mkdir(parents=True, exist_ok=True)
    login_id = int.from_bytes(os.urandom(4), "big") or 1

    with tempfile.TemporaryDirectory(prefix="vg-steam-local-") as tmp:
        tmp_path = Path(tmp)
        os.chmod(tmp_path, 0o700)
        run_env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path)}
        home_iso = Path.home() / ".local" / "share" / "IsolatedStorage"
        try:
            # Trigger .NET IsolatedStorage to create its exact AssemFiles dir, then copy account.config in
            subprocess.run([str(dd_bin), "-V"], cwd=tmp_path, env=run_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            search_roots = [tmp_path] + ([home_iso] if home_iso.is_dir() else [])
            for root in search_roots:
                for d in root.rglob("AssemFiles"):
                    if d.is_dir():
                        shutil.copy2(status.config_path, d / "account.config")
                        os.chmod(d / "account.config", 0o600)
            shutil.copy2(status.config_path, tmp_path / "account.config")
            os.chmod(tmp_path / "account.config", 0o600)

            cmd = [
                str(dd_bin),
                "-app", str(resolved.app_id),
                "-os", resolved.os_name,
                "-branch", branch,
                "-dir", str(target_dir),
                "-remember-password",
                "-loginid", str(login_id),
                "-max-downloads", "8",
            ]
            if status.username:
                cmd.extend(["-username", status.username])
            proc = subprocess.run(cmd, cwd=tmp_path, env=run_env, check=False)
            if proc.returncode != 0:
                raise SteamFetchError(
                    f"DepotDownloader failed for {resolved.name!r} (app {resolved.app_id}, exit {proc.returncode}): "
                    + " ".join(shlex.quote(c) for c in cmd)
                )
        finally:
            if home_iso.is_dir():
                shutil.rmtree(home_iso, ignore_errors=True)

    if resolved.os_name == "linux":
        _ensure_linux_executables(target_dir)
    _write_local_manifest(steam_root, resolved.app_id, resolved.install_dir, resolved.name)
    return {
        "store": "steam",
        "app_id": resolved.app_id,
        "name": resolved.name,
        "os": resolved.os_name,
        "install_dir": str(target_dir),
        "already_installed": False,
    }
