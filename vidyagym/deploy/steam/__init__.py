"""Unattended Steam game acquisition with revocable tokens and private GCS caching."""

from vidyagym.deploy.steam.auth import (
    DEFAULT_DEPOT_DOWNLOADER_VERSION,
    SteamAuthError,
    SteamAuthStatus,
    SteamAuthStore,
    depot_downloader_url,
    ensure_depot_downloader,
    steam_login,
)
from vidyagym.deploy.steam.fetch import (
    SteamCache,
    SteamFetchError,
    SteamFetchResult,
    fetch_steam_game,
    render_appmanifest_acf,
    render_libraryfolders_vdf,
)
from vidyagym.deploy.steam.offline import (
    SteamOfflineError,
    SteamOfflineResult,
    discover_local_steam_dir,
    parse_primary_loginuser,
    render_offline_loginusers_vdf,
    render_offline_registry_vdf,
    sync_steam_offline,
)

__all__ = [
    "DEFAULT_DEPOT_DOWNLOADER_VERSION",
    "SteamAuthError",
    "SteamAuthStatus",
    "SteamAuthStore",
    "SteamCache",
    "SteamFetchError",
    "SteamFetchResult",
    "SteamOfflineError",
    "SteamOfflineResult",
    "depot_downloader_url",
    "discover_local_steam_dir",
    "ensure_depot_downloader",
    "fetch_steam_game",
    "parse_primary_loginuser",
    "render_appmanifest_acf",
    "render_libraryfolders_vdf",
    "render_offline_loginusers_vdf",
    "render_offline_registry_vdf",
    "steam_login",
    "sync_steam_offline",
]
