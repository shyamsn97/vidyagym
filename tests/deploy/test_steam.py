"""Tests for `vidyagym.deploy.steam` auth, manifests, GCS private cache, and token hygiene."""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from vidyagym.deploy.config import SteamConfig
from vidyagym.deploy.providers.base import ExecResult, JobResult
from vidyagym.deploy.steam.auth import SteamAuthStore, depot_downloader_url
from vidyagym.deploy.steam.fetch import (
    SteamCache,
    SteamFetchError,
    fetch_steam_game,
    render_appmanifest_acf,
    render_libraryfolders_vdf,
)


def test_depot_downloader_urls() -> None:
    assert depot_downloader_url("3.4.0", system="Darwin", machine="arm64").endswith(
        "DepotDownloader_3.4.0/DepotDownloader-macos-arm64.zip"
    )
    assert depot_downloader_url("3.4.0", system="Linux", machine="x86_64").endswith(
        "DepotDownloader_3.4.0/DepotDownloader-linux-x64.zip"
    )


def test_auth_store_permissions_and_logout(tmp_path: Path) -> None:
    store = SteamAuthStore(tmp_path / "steam-auth")
    assert not store.status().logged_in

    store.ensure_dir()
    store.config_path.write_text("revocable-token-data", encoding="utf-8")
    store.save_meta("shyam_steam")

    st = store.status()
    assert st.logged_in is True
    assert st.username == "shyam_steam"
    assert st.permissions_ok is True
    if os.name == "posix":
        assert stat.S_IMODE(store.config_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(store.auth_dir.stat().st_mode) == 0o700

    store.logout()
    assert not store.status().logged_in


def test_steam_manifest_rendering() -> None:
    acf = render_appmanifest_acf(2868840, "Slay the Spire 2", "Slay the Spire 2")
    assert '"appid"\t\t"2868840"' in acf
    assert '"installdir"\t\t"Slay the Spire 2"' in acf

    vdf = render_libraryfolders_vdf("/home/gcpuser/.local/share/Steam", [2868840, 2379780])
    assert '"/home/gcpuser/.local/share/Steam"' in vdf
    assert '"2868840"' in vdf
    assert '"2379780"' in vdf


def test_steam_cache_rejects_public_bucket() -> None:
    class FakeBucket:
        iam_configuration = SimpleNamespace(
            uniform_bucket_level_access_enabled=True,
            public_access_prevention="enforced",
        )

        def patch(self) -> None:
            return None

        def get_iam_policy(self, requested_policy_version: int = 3) -> Any:
            return SimpleNamespace(
                bindings=[{"role": "roles/storage.objectViewer", "members": ["allUsers"]}]
            )

    class FakeClient:
        def lookup_bucket(self, name: str) -> Any:
            return FakeBucket()

    cache = SteamCache("bad-public-bucket", client=FakeClient())
    with pytest.raises(SteamFetchError, match="public IAM binding"):
        cache.ensure_private_bucket()


def test_fetch_steam_game_always_wipes_transient_token(tmp_path: Path) -> None:
    store = SteamAuthStore(tmp_path / "steam-auth")
    store.ensure_dir()
    store.config_path.write_text("token", encoding="utf-8")
    store.save_meta("shyam")

    exec_cmds: list[str] = []

    class FakeProvider:
        def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
            exec_cmds.append(command)
            if "mktemp -d /tmp/vg-steam-tok" in command:
                return ExecResult(returncode=0, stdout="/tmp/vg-steam-tok-abc123", stderr="")
            if 'printf \'%s\' "$HOME"' in command:
                return ExecResult(returncode=0, stdout="/home/gcpuser", stderr="")
            return ExecResult(returncode=0, stdout="", stderr="")

        def rsync(
            self,
            name: str,
            src: str,
            dst: str,
            *,
            direction: Literal["up", "down"],
            excludes: Sequence[str] = (),
        ) -> None:
            return None

        def launch_job(
            self,
            name: str,
            script: str,
            *,
            workdir: Path | None = None,
            env: dict[str, str] | None = None,
            file_mounts: dict[str, str] | None = None,
            capture_output: bool = False,
        ) -> JobResult:
            # Simulate DepotDownloader failure to verify token cleanup still executes!
            return JobResult(job_id=1, status="FAILED", output="", exit_code=1)

    with pytest.raises(SteamFetchError, match="DepotDownloader failed"):
        fetch_steam_game(
            FakeProvider(),  # type: ignore[arg-type]
            "dev",
            2868840,
            os_name="linux",
            steam_config=SteamConfig(auth_dir=store.auth_dir),
            auth_store=store,
        )

    assert any("rm -rf /tmp/vg-steam-tok-abc123" in c for c in exec_cmds)


def test_steam_offline_vdf_helpers() -> None:
    from vidyagym.deploy.steam.offline import (
        parse_primary_loginuser,
        render_offline_loginusers_vdf,
        render_offline_registry_vdf,
    )

    sample = '''"users"
{
\t"76561198032590387"
\t{
\t\t"AccountName"\t\t"kilbanshee"
\t\t"RememberPassword"\t\t"0"
\t\t"WantsOfflineMode"\t\t"0"
\t\t"SkipOfflineModeWarning"\t\t"0"
\t\t"AllowAutoLogin"\t\t"0"
\t\t"MostRecent"\t\t"1"
\t}
}
'''
    sid64, acct, aid3 = parse_primary_loginuser(sample)
    assert sid64 == "76561198032590387"
    assert acct == "kilbanshee"
    assert aid3 == 72324659

    rewritten = render_offline_loginusers_vdf(sample)
    assert '"WantsOfflineMode"\t\t"1"' in rewritten
    assert '"SkipOfflineModeWarning"\t\t"1"' in rewritten
    assert '"AllowAutoLogin"\t\t"1"' in rewritten
    assert '"RememberPassword"\t\t"1"' in rewritten

    reg = render_offline_registry_vdf("kilbanshee")
    assert '"AutoLoginUser"\t\t"kilbanshee"' in reg


def test_fetch_steam_workshop_pubfile(tmp_path: Path) -> None:
    store = SteamAuthStore(tmp_path / "steam-auth")
    store.ensure_dir()
    store.config_path.write_text("token", encoding="utf-8")
    store.save_meta("shyam")

    launched_scripts: list[str] = []

    class FakeProvider:
        def exec(self, name: str, command: str, *, env: dict[str, str] | None = None) -> ExecResult:
            if "mktemp -d /tmp/vg-steam-tok" in command:
                return ExecResult(returncode=0, stdout="/tmp/vg-steam-tok-ws1", stderr="")
            return ExecResult(returncode=0, stdout="", stderr="")

        def rsync(
            self,
            name: str,
            src: str,
            dst: str,
            *,
            direction: Literal["up", "down"],
            excludes: Sequence[str] = (),
        ) -> None:
            return None

        def launch_job(
            self,
            name: str,
            script: str,
            *,
            workdir: Path | None = None,
            env: dict[str, str] | None = None,
            file_mounts: dict[str, str] | None = None,
            capture_output: bool = False,
        ) -> JobResult:
            launched_scripts.append(script)
            return JobResult(job_id=1, status="SUCCEEDED", output="", exit_code=0)

    res = fetch_steam_game(
        FakeProvider(),  # type: ignore[arg-type]
        "modal-test",
        730,
        pubfile=3070244462,
        steam_config=SteamConfig(auth_dir=store.auth_dir),
        auth_store=store,
    )
    assert res.install_dir.endswith("/steamapps/workshop/content/730/3070244462")
    assert any("-app 730 -pubfile 3070244462" in s for s in launched_scripts)


def test_modal_provider_baked_1080p_and_steam_shims() -> None:
    from vidyagym.deploy.providers.modal_provider import (
        GVISOR_PIPE2_SHIM_C,
        MODAL_ENTRYPOINT_SH,
        MODAL_ENV_SH,
        STEAM_MODAL_SHIM_SH,
        XORG_DUMMY_CONF,
    )

    assert "1920x1080_60.00" in XORG_DUMMY_CONF
    assert "O_DIRECT" in GVISOR_PIPE2_SHIM_C
    assert "STEAM_STEAMRT_RECURSION_GUARD=1" in STEAM_MODAL_SHIM_SH
    assert "unset PULSE_SERVER" in STEAM_MODAL_SHIM_SH
    assert "/usr/local/bin/steam -noverifyfiles -nobootstrapupdate -silent -offline" in MODAL_ENTRYPOINT_SH
    assert "XDG_RUNTIME_DIR" in MODAL_ENV_SH
    assert "/tmp/runtime-root" in MODAL_ENV_SH
    assert "/tmp/runtime-root" in MODAL_ENTRYPOINT_SH
    assert "/usr/lib/x86_64-linux-gnu/libfreetype.so.6" in MODAL_ENV_SH
