"""Unit tests for core `vidyagym.runtime.steam` and `vidyagym steam` CLI."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from vidyagym.cli.app import app
from vidyagym.runtime import steam


def test_depot_downloader_urls() -> None:
    assert steam.depot_downloader_url("3.4.0", system="Darwin", machine="arm64").endswith(
        "DepotDownloader_3.4.0/DepotDownloader-macos-arm64.zip"
    )
    assert steam.depot_downloader_url("3.4.0", system="Linux", machine="x86_64").endswith(
        "DepotDownloader_3.4.0/DepotDownloader-linux-x64.zip"
    )
    assert steam.depot_downloader_url("3.4.0", system="Windows", machine="AMD64").endswith(
        "DepotDownloader_3.4.0/DepotDownloader-windows-x64.zip"
    )


def test_auth_store_permissions_and_logout(tmp_path: Path) -> None:
    store = steam.SteamAuthStore(tmp_path / "steam")
    assert not store.status().logged_in

    store.ensure_dir()
    store.config_path.write_bytes(b"token-bytes")
    store.save_meta("testuser")

    status = store.status()
    assert status.logged_in
    assert status.username == "testuser"
    assert status.permissions_ok
    if os.name == "posix":
        assert stat.S_IMODE(store.config_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(store.auth_dir.stat().st_mode) == 0o700

    store.logout()
    assert not store.status().logged_in


def test_steam_login_never_combines_qr_and_username(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_bin = tmp_path / "DepotDownloader"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(steam, "ensure_depot_downloader", lambda *a, **kw: fake_bin)
    monkeypatch.setattr(steam, "_isolated_storage_roots", lambda extra=None: [r / "IsolatedStorage" for r in (extra or [])])

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, env, check):
        seen_cmds.append(list(cmd))
        cfg = Path(cwd) / "IsolatedStorage" / "a" / "b" / "Url.x" / "AssemFiles" / "account.config"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_bytes(b"\x01kilbanshee\x00\x00eyJhbGciOiJSUzI1NiJ9.payload")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(steam.subprocess, "run", fake_run)

    # Default QR login: passes -qr and -os windows, does NOT pass -username, auto-detects username
    st = steam.steam_login(auth_dir=tmp_path / "auth1")
    assert "-qr" in seen_cmds[0]
    assert "-os" in seen_cmds[0] and "windows" in seen_cmds[0]
    assert "-username" not in seen_cmds[0]
    assert st.logged_in
    assert st.username == "kilbanshee"

    # Explicit username: passes -username, does NOT pass -qr
    st2 = steam.steam_login(username="alice", use_qr=True, auth_dir=tmp_path / "auth2")
    assert "-username" in seen_cmds[1]
    assert "-qr" not in seen_cmds[1]
    assert st2.username == "alice"


def test_fetch_depot_invokes_depot_downloader_and_writes_manifests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    auth_dir = tmp_path / "steam-auth"
    store = steam.SteamAuthStore(auth_dir)
    store.ensure_dir()
    store.config_path.write_bytes(b"fake-token")
    store.save_meta("kilbanshee")

    fake_bin = tmp_path / "DepotDownloader"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(steam, "ensure_depot_downloader", lambda *a, **kw: fake_bin)

    fake_steam_root = tmp_path / "Steam"
    monkeypatch.setattr(steam, "default_steam_root", lambda *a, **kw: fake_steam_root)
    monkeypatch.setattr(steam, "_isolated_storage_roots", lambda extra=None: [r / "IsolatedStorage" for r in (extra or [])])

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, env, check=False, capture_output=False):
        seen_cmds.append(list(cmd))
        if "-V" in cmd:
            (Path(cwd) / "IsolatedStorage" / "a" / "b" / "Url.x" / "AssemFiles").mkdir(
                parents=True, exist_ok=True
            )
            return SimpleNamespace(returncode=0)
        cfgs = list(Path(cwd).rglob("AssemFiles/account.config"))
        assert cfgs and cfgs[0].read_bytes() == b"fake-token"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(steam.subprocess, "run", fake_run)

    res = steam.fetch_depot(
        2868840,
        os_name="linux",
        branch="public-beta",
        install_name="Slay the Spire 2",
        auth_dir=auth_dir,
    )
    assert res.install_dir == fake_steam_root / "steamapps" / "common" / "Slay the Spire 2"
    dl_cmd = next(c for c in seen_cmds if "-app" in c)
    assert "2868840" in dl_cmd
    assert "-branch" in dl_cmd and "public-beta" in dl_cmd
    assert "-username" in dl_cmd and "kilbanshee" in dl_cmd

    acf = fake_steam_root / "steamapps" / "appmanifest_2868840.acf"
    vdf = fake_steam_root / "steamapps" / "libraryfolders.vdf"
    assert acf.is_file() and '"installdir"\t\t"Slay the Spire 2"' in acf.read_text()
    assert vdf.is_file() and '"2868840"\t\t"0"' in vdf.read_text()


def test_cli_steam_status_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "vg-home"))
    runner = CliRunner()
    res = runner.invoke(app, ["steam", "status", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["logged_in"] is False
