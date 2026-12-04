"""Token-based Steam authentication via DepotDownloader QR login (no stored passwords)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from vidyagym.deploy.config import SteamConfig

DEFAULT_DEPOT_DOWNLOADER_VERSION = "3.4.0"
# Steamworks Common Redistributables: owned by every Steam account; used with -manifest-only
# so `vg-infra steam login` completes QR auth without downloading game data.
LOGIN_PROBE_APP_ID = 228980


class SteamAuthError(RuntimeError):
    """Raised when Steam authentication or DepotDownloader setup fails."""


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
    raise SteamAuthError(f"Unsupported platform for DepotDownloader: {sys_name}/{arch}")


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
    bin_dir: Path,
    *,
    version: str = DEFAULT_DEPOT_DOWNLOADER_VERSION,
) -> Path:
    """Download and cache the local `DepotDownloader` binary if not already present."""

    bin_dir = bin_dir.expanduser().resolve()
    exe_name = "DepotDownloader.exe" if platform.system() == "Windows" else "DepotDownloader"
    target = bin_dir / f"depotdownloader-{version}" / exe_name
    if target.is_file():
        return target

    url = depot_downloader_url(version)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vg-dd-") as tmp:
        zip_path = Path(tmp) / "depotdownloader.zip"
        try:
            urllib.request.urlretrieve(url, zip_path)
        except OSError as exc:
            raise SteamAuthError(f"Failed to download DepotDownloader from {url}: {exc}") from exc

        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target.parent)

    if not target.is_file():
        raise SteamAuthError(f"DepotDownloader archive did not contain {exe_name} at {target}")

    if platform.system() != "Windows":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


@dataclass(frozen=True)
class SteamAuthStatus:
    """Local revocable Steam token status."""

    logged_in: bool
    username: str | None
    config_path: Path
    permissions_ok: bool


class SteamAuthStore:
    """Manages local revocable DepotDownloader login tokens with strict `0600` permissions."""

    def __init__(self, auth_dir: Path | None = None) -> None:
        self.auth_dir = (auth_dir or SteamConfig().auth_dir).expanduser()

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
        payload = {"username": username}
        self.meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self.tighten_permissions()

    def read_username(self) -> str | None:
        if not self.meta_path.is_file():
            return None
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            val = data.get("username")
            return str(val) if val else None
        except (OSError, ValueError):
            return None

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


def steam_login(
    config: SteamConfig | None = None,
    *,
    username: str | None = None,
    use_qr: bool = True,
    probe_app_id: int = LOGIN_PROBE_APP_ID,
) -> SteamAuthStatus:
    """Run interactive DepotDownloader login and store the revocable refresh token locally.

    Never stores a plaintext password; uses Steam Guard mobile QR code (`-qr`) by default.
    """

    cfg = config or SteamConfig()
    store = SteamAuthStore(cfg.auth_dir)
    store.ensure_dir()
    dd_bin = ensure_depot_downloader(cfg.bin_dir, version=cfg.depot_downloader_version)

    cmd = [
        str(dd_bin),
        "-app",
        str(probe_app_id),
        "-os",
        "windows",
        "-manifest-only",
        "-remember-password",
    ]
    # DepotDownloader rejects `-qr` combined with `-username`.
    if username:
        cmd.extend(["-username", username])
    elif use_qr:
        cmd.append("-qr")

    # Isolate DepotDownloader's config directory inside `store.auth_dir` so tokens stay scoped.
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(store.auth_dir)
    env["XDG_DATA_HOME"] = str(store.auth_dir)

    res = subprocess.run(cmd, cwd=str(store.auth_dir), env=env, check=False)

    # DepotDownloader 3.x stores tokens in .NET IsolatedStorage (`AssemFiles/account.config`).
    iso_roots = [
        store.auth_dir / "IsolatedStorage",
        Path.home() / "Library" / "Application Support" / "IsolatedStorage",
        Path.home() / ".local" / "share" / "IsolatedStorage",
    ]
    found: list[Path] = []
    for root in iso_roots:
        if root.is_dir():
            found.extend(root.rglob("AssemFiles/account.config"))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for alt_cfg in found:
        if alt_cfg.is_file() and alt_cfg.stat().st_size > 0:
            shutil.copy2(alt_cfg, store.config_path)
            break

    detected_user = username or _extract_username_from_config(store.config_path)
    store.save_meta(detected_user)
    store.tighten_permissions()

    status = store.status()
    if not status.logged_in or (res.returncode != 0 and detected_user is None):
        raise SteamAuthError(
            f"Steam login did not produce a saved token at {store.config_path} (exit={res.returncode})."
        )
    return status


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val, shift = 0, 0
    while idx < len(buf):
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7
    raise ValueError("truncated varint")


def _extract_username_from_config(config_path: Path) -> str | None:
    """Extract the Steam account name from DepotDownloader's `account.config` protobuf."""

    if not config_path.is_file():
        return None
    import re
    import zlib

    raw = config_path.read_bytes()
    blobs: list[bytes] = []
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS, 16 + zlib.MAX_WBITS):
        try:
            blobs.append(zlib.decompress(raw, wbits))
            break
        except zlib.error:
            continue
    blobs.append(raw)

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

    jwt_re = re.compile(rb"([a-zA-Z0-9_.-]{3,64}).{1,12}eyJ[A-Za-z0-9_-]{10,}")
    for blob in blobs:
        m = jwt_re.search(blob)
        if m:
            try:
                return m.group(1).decode("ascii")
            except UnicodeDecodeError:
                pass
    return None
