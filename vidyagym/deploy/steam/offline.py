"""Headless 64-bit Steam Offline Mode provisioning for Modal and Linux cloud hosts."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vidyagym.deploy.providers.base import ClusterProvider

REMOTE_STEAM_ROOT = "~/.local/share/Steam"
STEAMRT64_MANIFEST_URL = "https://client-update.steamstatic.com/steam_client_steamrt64"


class SteamOfflineError(RuntimeError):
    """Raised when syncing or booting headless Steam Offline Mode fails."""


@dataclass(frozen=True)
class SteamOfflineResult:
    """Outcome of syncing Steam Offline Mode onto a remote cluster/sandbox."""

    account_name: str
    steam_id64: str
    account_id3: int
    client_installed: bool
    offline_ready: bool
    uploaded_files: list[str]


def discover_local_steam_dir(override: Path | str | None = None) -> Path:
    """Locate the local Steam installation directory (macOS or Linux)."""

    if override is not None:
        p = Path(override).expanduser().resolve()
        if not (p / "config" / "loginusers.vdf").is_file():
            raise SteamOfflineError(f"No Steam config/loginusers.vdf found under {p}")
        return p

    candidates = [
        Path.home() / "Library/Application Support/Steam",
        Path.home() / ".local/share/Steam",
        Path.home() / ".steam/steam",
    ]
    for candidate in candidates:
        if (candidate / "config" / "loginusers.vdf").is_file():
            return candidate
    raise SteamOfflineError(
        "Could not find a local Steam installation with config/loginusers.vdf. "
        "Pass --steam-dir explicitly or sign into Steam once locally."
    )


def parse_primary_loginuser(loginusers_text: str) -> tuple[str, str, int]:
    """Return `(steam_id64, account_name, account_id3)` for the most-recent Steam account."""

    entries: list[tuple[bool, str, str]] = []
    for match in re.finditer(r'"(7656\d{13})"\s*\{([^}]+)\}', loginusers_text):
        sid64 = match.group(1)
        body = match.group(2)
        acct_m = re.search(r'"AccountName"\s+"([^"]+)"', body)
        if not acct_m:
            continue
        most_recent = bool(re.search(r'"MostRecent"\s+"1"', body))
        entries.append((most_recent, sid64, acct_m.group(1)))

    if not entries:
        raise SteamOfflineError("No Steam account entries found in loginusers.vdf")

    entries.sort(key=lambda item: not item[0])
    _, sid64, account_name = entries[0]
    account_id3 = int(sid64) - 76561197960265728
    return sid64, account_name, account_id3


def render_offline_loginusers_vdf(loginusers_text: str) -> str:
    """Rewrite `loginusers.vdf` so Steam starts directly in Offline Mode without prompts."""

    out = loginusers_text
    for key in ("WantsOfflineMode", "SkipOfflineModeWarning", "AllowAutoLogin", "RememberPassword"):
        out = re.sub(
            rf'"{key}"\s+"[^"]*"',
            f'"{key}"\t\t"1"',
            out,
        )
    return out


def render_offline_registry_vdf(account_name: str) -> str:
    """Render minimal `~/.steam/registry.vdf` setting `AutoLoginUser` for Offline Mode."""

    safe_acct = account_name.replace('"', "")
    return (
        '"Registry"\n'
        "{\n"
        '\t"HKCU"\n'
        "\t{\n"
        '\t\t"Software"\n'
        "\t\t{\n"
        '\t\t\t"Valve"\n'
        "\t\t\t{\n"
        '\t\t\t\t"Steam"\n'
        "\t\t\t\t{\n"
        '\t\t\t\t\t"language"\t\t"english"\n'
        f'\t\t\t\t\t"AutoLoginUser"\t\t"{safe_acct}"\n'
        '\t\t\t\t\t"AlreadyRetriedOfflineMode"\t\t"0"\n'
        '\t\t\t\t\t"CompletedOOBEStage1"\t\t"1"\n'
        "\t\t\t\t}\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t}\n"
        "}\n"
    )


def _install_steamrt64_script() -> str:
    """Python bootstrap script that downloads Valve's 64-bit Linux Steam client directly."""

    return f"""
set -euo pipefail
STEAM_DIR="$HOME/.local/share/Steam"
if [ -x "$STEAM_DIR/steamrt64/steam" ] && [ -f "$STEAM_DIR/steamrt64/steamui.so" ]; then
  echo "64-bit steamrt64 client already installed."
  exit 0
fi
mkdir -p "$STEAM_DIR/package"
python3 - <<'PYEOF'
import concurrent.futures, io, os, re, urllib.request, zipfile
from pathlib import Path

BASE = "https://client-update.steamstatic.com/"
DEST = Path.home() / ".local/share/Steam"
manifest = urllib.request.urlopen({STEAMRT64_MANIFEST_URL!r}).read().decode()
(DEST / "package" / "steam_client_steamrt64").write_text(manifest, encoding="utf-8")

blocks = re.findall(r'"([a-z0-9_]+)"\\s*\\{{([^}}]+)\\}}', manifest)
skip = {{"runtime_scout_steamrt64", "runtime_steamrt_steamrt64", "steamui_websrc_movies_all"}}
wanted = []
for name, body in blocks:
    if name in skip:
        continue
    m = re.search(r'"file"\\s+"([^"]+)"', body)
    if m:
        wanted.append((name, m.group(1)))

def fetch_one(item):
    name, fname = item
    data = urllib.request.urlopen(BASE + fname).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            rel = info.filename.replace("\\\\", "/")
            if not rel or rel.endswith("/"):
                (DEST / rel).mkdir(parents=True, exist_ok=True)
                continue
            target = DEST / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if (info.external_attr >> 16) & 0o120000 == 0o120000:
                link_target = zf.read(info).decode().replace("\\\\", "/")
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(link_target)
            else:
                with zf.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    os.chmod(target, mode)
    return name

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for _ in ex.map(fetch_one, wanted):
        pass
print(f"Installed {{len(wanted)}} steamrt64 packages into {{DEST}}")
PYEOF
chmod +x "$STEAM_DIR/steamrt64/steam" "$STEAM_DIR/steamrt64/steamwebhelper" "$STEAM_DIR/steam.sh" 2>/dev/null || true
"""


def sync_steam_offline(
    provider: ClusterProvider,
    cluster: str,
    *,
    local_steam_dir: Path | str | None = None,
    install_client: bool = True,
    start_steam: bool = True,
    wait_seconds: int = 35,
) -> SteamOfflineResult:
    """Sync portable Steam Offline Mode credentials/cache onto `cluster` and boot Steam offline."""

    steam_dir = discover_local_steam_dir(local_steam_dir)
    loginusers_path = steam_dir / "config" / "loginusers.vdf"
    raw_loginusers = loginusers_path.read_text(encoding="utf-8", errors="ignore")
    sid64, account_name, account_id3 = parse_primary_loginuser(raw_loginusers)

    local_vdf = steam_dir / "local.vdf"
    config_vdf = steam_dir / "config" / "config.vdf"
    if not local_vdf.is_file():
        raise SteamOfflineError(f"Missing {local_vdf}; sign into local Steam with 'Remember me' enabled.")
    if not config_vdf.is_file():
        raise SteamOfflineError(f"Missing {config_vdf}.")

    client_installed = False
    if install_client:
        res = provider.exec(cluster, _install_steamrt64_script())
        if not res.ok:
            raise SteamOfflineError(f"Failed installing 64-bit Steam client on {cluster!r}: {res.stderr}")
        client_installed = True

    prep = provider.exec(
        cluster,
        "\n".join(
            [
                "set -euo pipefail",
                f"mkdir -p $HOME/.local/share/Steam/config $HOME/.local/share/Steam/userdata/{account_id3}/config $HOME/.local/share/Steam/appcache $HOME/.steam",
                "ln -sfn $HOME/.local/share/Steam $HOME/.steam/steam",
                "ln -sfn $HOME/.local/share/Steam $HOME/.steam/root",
                "ln -sfn $HOME/.local/share/Steam/linux64 $HOME/.steam/sdk64",
                "ln -sfn $HOME/.local/share/Steam/linux32 $HOME/.steam/sdk32",
                "ln -sfn $HOME/.local/share/Steam/steamrt64 $HOME/.steam/bin64",
            ]
        ),
    )
    if not prep.ok:
        raise SteamOfflineError(f"Failed preparing Steam directories on {cluster!r}: {prep.stderr}")

    uploaded: list[str] = []
    with tempfile.TemporaryDirectory(prefix="vg-steam-offline-") as tmp:
        tmp_dir = Path(tmp)
        offline_lu = tmp_dir / "loginusers.vdf"
        offline_lu.write_text(render_offline_loginusers_vdf(raw_loginusers), encoding="utf-8")
        offline_reg = tmp_dir / "registry.vdf"
        offline_reg.write_text(render_offline_registry_vdf(account_name), encoding="utf-8")

        file_map: list[tuple[Path, str, bool]] = [
            (offline_lu, f"{REMOTE_STEAM_ROOT}/config/loginusers.vdf", True),
            (config_vdf, f"{REMOTE_STEAM_ROOT}/config/config.vdf", True),
            (local_vdf, f"{REMOTE_STEAM_ROOT}/local.vdf", True),
            (offline_reg, "~/.steam/registry.vdf", True),
            (offline_reg, f"{REMOTE_STEAM_ROOT}/.vg_registry.vdf", True),
            (
                steam_dir / "userdata" / str(account_id3) / "config" / "licensecache",
                f"{REMOTE_STEAM_ROOT}/userdata/{account_id3}/config/licensecache",
                False,
            ),
            (
                steam_dir / "userdata" / str(account_id3) / "config" / "localconfig.vdf",
                f"{REMOTE_STEAM_ROOT}/userdata/{account_id3}/config/localconfig.vdf",
                False,
            ),
            (steam_dir / "appcache" / "packageinfo.vdf", f"{REMOTE_STEAM_ROOT}/appcache/packageinfo.vdf", False),
            (steam_dir / "appcache" / "appinfo.vdf", f"{REMOTE_STEAM_ROOT}/appcache/appinfo.vdf", False),
        ]

        for src, dst, required in file_map:
            if not src.is_file():
                if required:
                    raise SteamOfflineError(f"Required local Steam file missing: {src}")
                continue
            provider.rsync(cluster, str(src), dst, direction="up")
            uploaded.append(dst)

    provider.exec(
        cluster,
        "chmod 600 $HOME/.local/share/Steam/config/loginusers.vdf "
        "$HOME/.local/share/Steam/config/config.vdf "
        "$HOME/.local/share/Steam/local.vdf "
        "$HOME/.local/share/Steam/.vg_registry.vdf "
        "$HOME/.steam/registry.vdf 2>/dev/null || true",
    )

    offline_ready = False
    if start_steam:
        boot_cmd = "\n".join(
            [
                "set -euo pipefail",
                "source $HOME/.vidyagym-infra/env.sh 2>/dev/null || true",
                "unset PULSE_SERVER",
                "pkill -x steam 2>/dev/null || true",
                "pkill -x steamwebhelper 2>/dev/null || true",
                "sleep 1",
                "rm -f $HOME/.steam/steam.pid $HOME/.steam/starting $HOME/.local/share/Steam/.crash $HOME/.local/share/Steam/logs/steamui_login.txt",
                "STEAM_BIN=$(command -v steam || echo $HOME/.local/share/Steam/steamrt64/steam)",
                'nohup setsid "$STEAM_BIN" -noverifyfiles -nobootstrapupdate -silent -offline -no-browser -nofriendsui -nochatui >/tmp/steam-offline.log 2>&1 </dev/null &',
                f"for _ in $(seq 1 {max(1, int(wait_seconds))}); do",
                "  if grep -q 'SetLoginState: Success - OK' $HOME/.local/share/Steam/logs/steamui_login.txt 2>/dev/null; then",
                "    echo OFFLINE_OK",
                "    exit 0",
                "  fi",
                "  sleep 1",
                "done",
                "echo OFFLINE_PENDING",
            ]
        )
        boot_res = provider.exec(cluster, boot_cmd)
        offline_ready = "OFFLINE_OK" in boot_res.stdout

    return SteamOfflineResult(
        account_name=account_name,
        steam_id64=sid64,
        account_id3=account_id3,
        client_installed=client_installed,
        offline_ready=offline_ready,
        uploaded_files=uploaded,
    )
