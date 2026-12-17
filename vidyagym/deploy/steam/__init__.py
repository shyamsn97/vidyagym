"""Unattended Steam game acquisition with revocable tokens and optional GCS caching."""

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

__all__ = [
    "DEFAULT_DEPOT_DOWNLOADER_VERSION",
    "SteamAuthError",
    "SteamAuthStatus",
    "SteamAuthStore",
    "SteamCache",
    "SteamFetchError",
    "SteamFetchResult",
    "depot_downloader_url",
    "ensure_depot_downloader",
    "fetch_steam_game",
    "render_appmanifest_acf",
    "render_libraryfolders_vdf",
    "steam_login",
]
