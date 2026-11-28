"""Build-run ownership uses only temporary fake games and packages."""

from __future__ import annotations

import json
import os

import pytest

from vidyagym.builder import ownership
from vidyagym.package.install import finalize_build_run, install, read_receipt
from vidyagym.package.manifest import load_manifest
from vidyagym.runtime.launch.game import Game, LaunchError


def _activate(tmp_path, monkeypatch):
    run_id, journal = ownership.create_journal(tmp_path)
    monkeypatch.setenv(ownership.BUILD_RUN_ENV, run_id)
    monkeypatch.setenv(ownership.BUILD_JOURNAL_ENV, str(journal))
    return journal


def _fake_install_package(tmp_path):
    package = tmp_path / "vidyagym-owned"
    game = tmp_path / "fake-game"
    (package / "bridge").mkdir(parents=True)
    (game / "mods").mkdir(parents=True)
    (package / "bridge" / "owned.jar").write_bytes(b"new")
    (game / "mods" / "owned.jar").write_bytes(b"original")
    executable = game / "fake-game"
    executable.write_text("#!/bin/sh\nsleep 30\n")
    executable.chmod(0o755)
    command = ["{game_dir}/fake-game"]
    (package / "vidyagym.yaml").write_text(
        "id: owned\nplatform: any\n"
        f"game_dir: [{json.dumps(str(game))}]\n"
        f"launch: {json.dumps(command)}\n"
        "port: 39871\nready_timeout_s: 2\n"
        "install: {from: bridge/owned.jar, to: mods/}\n"
        "tasks: {main: fake}\n"
    )
    return package, game


def test_builder_install_is_provisional_and_rolls_back(tmp_path, monkeypatch):
    journal = _activate(tmp_path, monkeypatch)
    package, game = _fake_install_package(tmp_path)

    result = install(package, pip=False, build=False)

    assert result["state"] == "provisional"
    assert (game / "mods" / "owned.jar").read_bytes() == b"new"
    state = json.loads(journal.read_text())
    assert state["packages"]["owned"]["preflight"]["state"] == "clean"

    finalize_build_run(False, reason="agent failed")
    assert (game / "mods" / "owned.jar").read_bytes() == b"original"
    assert read_receipt("owned") is None
    assert json.loads(journal.read_text())["state"] == "rolled_back"


def test_builder_install_commits_only_after_success(tmp_path, monkeypatch):
    _activate(tmp_path, monkeypatch)
    package, game = _fake_install_package(tmp_path)

    install(package, pip=False, build=False)
    finalize_build_run(True)

    receipt = read_receipt("owned")
    assert receipt["state"] == "committed"
    assert receipt["build_run_id"] == os.environ[ownership.BUILD_RUN_ENV]
    assert (game / "mods" / "owned.jar").read_bytes() == b"new"


def test_failed_launch_retries_are_bounded_and_persisted(tmp_path, monkeypatch):
    journal = _activate(tmp_path, monkeypatch)
    manifest = tmp_path / "vidyagym.yaml"

    def write(command):
        manifest.write_text(
            "id: launchfail\nplatform: any\nport: 39872\n"
            f"launch: {json.dumps([command])}\ntasks: {{main: fake}}\n"
        )

    write("missing-launch-one")
    with pytest.raises(LaunchError, match="could not start"):
        Game(load_manifest(tmp_path), via="native").launch()
    with pytest.raises(LaunchError, match="identical launch retry rejected"):
        Game(load_manifest(tmp_path), via="native").launch()

    write("missing-launch-two")
    with pytest.raises(LaunchError, match="could not start"):
        Game(load_manifest(tmp_path), via="native").launch()
    write("missing-launch-three")
    with pytest.raises(LaunchError, match="materially different"):
        Game(load_manifest(tmp_path), via="native").launch()

    failures = json.loads(journal.read_text())["packages"]["launchfail"][
        "launch_failures"
    ]
    assert len(failures) == 2
    assert all(item["signature"] == item["signature"].lower() for item in failures)


@pytest.mark.parametrize("terminal", ["STOP_FAILED", "REBOOT_REQUIRED"])
def test_failed_stop_allows_zero_retries(tmp_path, monkeypatch, terminal):
    _activate(tmp_path, monkeypatch)
    key = ownership.require_launch_allowed("stuck", "native", ["fake-game"])
    ownership.record_launch_failure("stuck", "native", key, terminal, terminal=terminal)

    with pytest.raises(ownership.BuildOwnershipError, match="no launch retry"):
        ownership.require_launch_allowed("stuck", "other", ["other-game"])
