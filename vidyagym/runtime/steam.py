"""Token-based Steam authentication and depot fetching via DepotDownloader.

Never stores plaintext Steam passwords: `steam_login()` uses Steam Guard mobile QR login (`-qr`)
by default and stores only DepotDownloader's revocable refresh token under `~/.vidyagym/steam/`
with `0600` permissions.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vidyagym.paths import bin_dir, steam_dir

DEFAULT_DEPOT_DOWNLOADER_VERSION = "3.4.0"
# Steamworks Common Redistributables: owned by every Steam account; used with -manifest-only
# so `vidyagym steam login` completes QR auth without downloading game data.
LOGIN_PROBE_APP_ID = 228980

DepotOS = Literal["linux", "windows", "macos"]


class SteamError(RuntimeError):
    """Raised when Steam authentication or depot fetching fails."""


def depot_downloader_asset(system: str | None = None, machine: str | None = None) -> str:
    """Resolve the self-contained DepotDownloader release archive name for an OS/arch."""

    sys_name = (system or platform.system()).lower()
    arch = (machine or platform.machine()).lower()

    if sys_name == "darwin":
        arch_tag = "arm64" if arch in {"arm64", "aarch64"} else "x64"
        return f"DepotDownloader-macos-{arch_tag}.zip"
    if sys_name == "linux":
        arch_tag = "arm64" if arch in {"arm64", "aarch64"} else "x64"
        return f"DepotDownloader-linux-{arch_tag}.zip"
    if sys_name == "windows":
        arch_tag = "arm64" if arch in {"arm64", "aarch64"} else "x64"
        return f"DepotDownloader-windows-{arch_tag}.zip"
    raise SteamError(f"Unsupported platform for DepotDownloader: {sys_name}/{arch}")


def depot_downloader_url(
    version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> str:
    """Official GitHub release URL for a pinned DepotDownloader zip archive."""

    asset = depot_downloader_asset(system=system, machine=machine)
    return (
        f"https://github.com/SteamRE/DepotDownloader/releases/download/"
        f"DepotDownloader_{version}/{asset}"
    )


def ensure_depot_downloader(
    target_bin_dir: Path | None = None,
    *,
    version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION,
) -> Path:
    """Download and cache the local `DepotDownloader` binary if not already present."""

    root = (target_bin_dir or bin_dir()).expanduser().resolve()
    exe_name = "DepotDownloader.exe" if platform.system() == "Windows" else "DepotDownloader"
    target = root / f"depotdownloader-{version}" / exe_name
    if target.is_file():
        return target

    url = depot_downloader_url(version)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vg-dd-") as tmp:
        zip_path = Path(tmp) / "depotdownloader.zip"
        try:
            urllib.request.urlretrieve(url, zip_path)
        except OSError as exc:
            raise SteamError(f"Failed to download DepotDownloader from {url}: {exc}") from exc

        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target.parent)

    if not target.is_file():
        raise SteamError(f"DepotDownloader archive did not contain {exe_name} at {target}")

    if platform.system() != "Windows":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def default_steam_root(system: str | None = None) -> Path:
    """Default local Steam root directory for registering fetched depots."""

    sys_name = (system or platform.system()).lower()
    if sys_name == "darwin":
        return Path.home() / "Library" / "Application Support" / "Steam"
    if sys_name == "windows":
        return Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam"
    return Path.home() / ".local" / "share" / "Steam"


def render_appmanifest_acf(
    app_id: int,
    install_dir: str,
    name: str,
    *,
    build_id: str = "0",
) -> str:
    """Render a minimal Valve KeyValues `appmanifest_<app_id>.acf` for discovery."""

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


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val, shift = 0, 0
    while idx < len(buf):
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7
    raise ValueError("truncated protobuf varint")


def _extract_username_from_config(config_path: Path) -> str | None:
    """Extract the first Steam account name from DepotDownloader's `account.config` protobuf."""

    if not config_path.is_file():
        return None
    raw = config_path.read_bytes()
    blobs: list[bytes] = []
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS, 16 + zlib.MAX_WBITS):
        try:
            blobs.append(zlib.decompress(raw, wbits))
            break
        except zlib.error:
            continue
    blobs.append(raw)

    # ProtoBuf AccountSettingsStore: field 4 = LoginTokens map<string, string> (key=field 1).
    for data in blobs:
        try:
            i = 0
            while i < len(data):
                tag, i = _read_varint(data, i)
                field_no, wire = tag >> 3, tag & 7
                if wire == 0:
                    _, i = _read_varint(data, i)
                elif wire == 1:
                    i += 8
                elif wire == 5:
                    i += 4
                elif wire == 2:
                    ln, i = _read_varint(data, i)
                    sub = data[i : i + ln]
                    i += ln
                    if field_no == 4:
                        j = 0
                        while j < len(sub):
                            stag, j = _read_varint(sub, j)
                            sfield, swire = stag >> 3, stag & 7
                            if swire == 0:
                                _, j = _read_varint(sub, j)
                            elif swire == 2:
                                sln, j = _read_varint(sub, j)
                                sval = sub[j : j + sln]
                                j += sln
                                if sfield == 1:
                                    name = sval.decode("utf-8", errors="ignore").strip()
                                    if name:
                                        return name
                            else:
                                break
                else:
                    break
        except ValueError:
            pass

    # Fallback regex for plain/test fixtures
    jwt_re = re.compile(rb"([a-zA-Z0-9_.-]{3,64}).{1,12}eyJ[A-Za-z0-9_-]{10,}")
    for blob in blobs:
        match = jwt_re.search(blob)
        if match:
            try:
                return match.group(1).decode("ascii")
            except UnicodeDecodeError:
                pass
    return None


@dataclass(frozen=True)
class SteamAuthStatus:
    """Local revocable Steam token status."""

    logged_in: bool
    username: str | None
    config_path: Path
    permissions_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "logged_in": self.logged_in,
            "username": self.username,
            "config_path": str(self.config_path),
            "permissions_ok": self.permissions_ok,
        }


class SteamAuthStore:
    """Manages local revocable DepotDownloader login tokens with strict `0600` permissions."""

    def __init__(self, auth_dir: Path | None = None) -> None:
        self.auth_dir = (auth_dir or steam_dir()).expanduser()

    @property
    def config_path(self) -> Path:
        return self.auth_dir / "account.config"

    @property
    def meta_path(self) -> Path:
        return self.auth_dir / "meta.json"

    def ensure_dir(self) -> None:
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            self.auth_dir.chmod(0o700)

    def tighten_permissions(self) -> None:
        if os.name != "posix":
            return
        if self.auth_dir.is_dir():
            self.auth_dir.chmod(0o700)
        for path in (self.config_path, self.meta_path):
            if path.is_file():
                path.chmod(0o600)

    def save_meta(self, username: str | None) -> None:
        self.ensure_dir()
        self.meta_path.write_text(
            json.dumps({"username": username}, indent=2) + "\n",
            encoding="utf-8",
        )
        self.tighten_permissions()

    def read_username(self) -> str | None:
        if self.meta_path.is_file():
            try:
                data = json.loads(self.meta_path.read_text(encoding="utf-8"))
                val = data.get("username")
                if val:
                    return str(val)
            except (OSError, ValueError):
                pass
        return _extract_username_from_config(self.config_path)

    def status(self) -> SteamAuthStatus:
        exists = self.config_path.is_file() and self.config_path.stat().st_size > 0
        perms_ok = True
        if exists and os.name == "posix":
            mode = stat.S_IMODE(self.config_path.stat().st_mode)
            perms_ok = (mode & 0o077) == 0
        return SteamAuthStatus(
            logged_in=exists,
            username=self.read_username(),
            config_path=self.config_path,
            permissions_ok=perms_ok,
        )

    def logout(self) -> None:
        if self.auth_dir.is_dir():
            shutil.rmtree(self.auth_dir)
        for iso_cfg in _find_isolated_storage_configs():
            try:
                iso_cfg.unlink()
            except OSError:
                pass


def _isolated_storage_roots(extra_roots: list[Path] | None = None) -> list[Path]:
    roots: list[Path] = []
    for root in extra_roots or []:
        roots.append(root / "IsolatedStorage")
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        roots.append(Path(xdg_data).expanduser() / "IsolatedStorage")
    roots.extend(
        [
            Path.home() / "Library" / "Application Support" / "IsolatedStorage",
            Path.home() / ".local" / "share" / "IsolatedStorage",
        ]
    )
    seen: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.append(r)
    return seen


def _find_isolated_storage_configs(extra_roots: list[Path] | None = None) -> list[Path]:
    """Find DepotDownloader `account.config` files stored in .NET IsolatedStorage, newest first."""

    found: list[Path] = []
    for root in _isolated_storage_roots(extra_roots):
        if root.is_dir():
            found.extend(root.glob("*/*/Url.*/AssemFiles/account.config"))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found


def steam_login(
    *,
    username: str | None = None,
    use_qr: bool = True,
    probe_app_id: int = LOGIN_PROBE_APP_ID,
    auth_dir: Path | None = None,
    target_bin_dir: Path | None = None,
    version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION,
) -> SteamAuthStatus:
    """Run interactive DepotDownloader login and store a revocable refresh token locally.

    Uses Steam Guard mobile QR code (`-qr`) by default so no username or password is needed.
    """

    store = SteamAuthStore(auth_dir)
    store.ensure_dir()
    dd_bin = ensure_depot_downloader(target_bin_dir, version=version)

    cmd = [
        str(dd_bin),
        "-app",
        str(probe_app_id),
        "-os",
        "windows",
        "-manifest-only",
        "-remember-password",
    ]
    # DepotDownloader rejects combining `-qr` with `-username`.
    if username:
        cmd.extend(["-username", username])
    elif use_qr:
        cmd.append("-qr")

    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(store.auth_dir)
    env["XDG_DATA_HOME"] = str(store.auth_dir)

    res = subprocess.run(cmd, cwd=str(store.auth_dir), env=env, check=False)

    # DepotDownloader 3.x stores tokens in .NET IsolatedStorage (`AssemFiles/account.config`).
    for candidate in _find_isolated_storage_configs([store.auth_dir]):
        if candidate.is_file() and candidate.stat().st_size > 0:
            shutil.copy2(candidate, store.config_path)
            break

    detected_user = username or _extract_username_from_config(store.config_path)
    store.save_meta(detected_user)
    store.tighten_permissions()

    status = store.status()
    if not status.logged_in or (res.returncode != 0 and detected_user is None):
        raise SteamError(
            f"Steam login did not produce a saved token at {store.config_path} (exit={res.returncode})."
        )
    return status


@dataclass(frozen=True)
class DepotFetchResult:
    """Result of downloading a Steam depot locally."""

    app_id: int
    os_name: DepotOS
    branch: str
    install_dir: Path

    def to_dict(self) -> dict[str, object]:
        return {
            "app_id": self.app_id,
            "os": self.os_name,
            "branch": self.branch,
            "install_dir": str(self.install_dir),
        }


def fetch_depot(
    app_id: int,
    *,
    os_name: DepotOS = "linux",
    branch: str = "public",
    install_name: str | None = None,
    dest_dir: Path | None = None,
    register_steam_manifest: bool = True,
    auth_dir: Path | None = None,
    target_bin_dir: Path | None = None,
    version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION,
) -> DepotFetchResult:
    """Download an owned Steam app depot locally using the saved revocable token."""

    store = SteamAuthStore(auth_dir)
    status = store.status()
    if not status.logged_in:
        raise SteamError(
            f"No local Steam token found at {status.config_path}. Run `vidyagym steam login` first."
        )

    dd_bin = ensure_depot_downloader(target_bin_dir, version=version)
    dir_name = install_name or f"app_{app_id}"
    steam_root = default_steam_root()
    target_dir = (
        dest_dir.expanduser().resolve()
        if dest_dir is not None
        else (steam_root / "steamapps" / "common" / dir_name)
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vg-steam-run-") as tmp:
        tok_root = Path(tmp)
        if os.name == "posix":
            tok_root.chmod(0o700)

        env = os.environ.copy()
        env["XDG_CONFIG_HOME"] = str(tok_root)
        env["XDG_DATA_HOME"] = str(tok_root)

        # Ensure DepotDownloader's IsolatedStorage contains the saved account.config.
        iso_targets = _find_isolated_storage_configs([store.auth_dir, tok_root])
        if not iso_targets:
            subprocess.run([str(dd_bin), "-V"], cwd=str(tok_root), env=env, capture_output=True, check=False)
            for root in _isolated_storage_roots([tok_root]):
                if root.is_dir():
                    for assem in root.rglob("AssemFiles"):
                        shutil.copy2(store.config_path, assem / "account.config")
        else:
            for existing in iso_targets:
                if existing.resolve() != store.config_path.resolve():
                    shutil.copy2(store.config_path, existing)

        login_id = int.from_bytes(os.urandom(4), "big") or 1
        cmd = [
            str(dd_bin),
            "-app",
            str(app_id),
            "-os",
            os_name,
            "-branch",
            branch,
            "-loginid",
            str(login_id),
            "-remember-password",
            "-dir",
            str(target_dir),
        ]
        if status.username:
            cmd.extend(["-username", status.username])

        res = subprocess.run(cmd, cwd=str(tok_root), env=env, check=False)
        if res.returncode != 0:
            raise SteamError(f"DepotDownloader failed for app {app_id} (exit={res.returncode}).")

    if register_steam_manifest and dest_dir is None:
        steamapps = steam_root / "steamapps"
        steamapps.mkdir(parents=True, exist_ok=True)
        (steamapps / f"appmanifest_{app_id}.acf").write_text(
            render_appmanifest_acf(app_id, dir_name, dir_name),
            encoding="utf-8",
        )
        vdf_path = steamapps / "libraryfolders.vdf"
        if not vdf_path.is_file():
            existing_ids = [app_id]
            for acf in steamapps.glob("appmanifest_*.acf"):
                stem_id = acf.stem.removeprefix("appmanifest_")
                if stem_id.isdigit():
                    existing_ids.append(int(stem_id))
            vdf_path.write_text(
                render_libraryfolders_vdf(str(steam_root), existing_ids),
                encoding="utf-8",
            )

    return DepotFetchResult(
        app_id=app_id,
        os_name=os_name,
        branch=branch,
        install_dir=target_dir,
    )
