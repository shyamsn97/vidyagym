"""Focused compatibility fingerprint tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from vidyagym.cli import app
from vidyagym.package import load_manifest
from vidyagym.package.fingerprints import (
    artifact_fingerprints,
    game_fingerprint,
    source_fingerprint,
)


def _manifest(root: Path, extra: str = "") -> None:
    (root / "vidyagym.yaml").write_text(
        "id: test\nplatform: windows\nport: 1\ntasks: {main: test}\n" + extra,
        encoding="utf-8",
    )


def test_old_manifest_defaults_to_unverified(tmp_path):
    _manifest(tmp_path)
    compatibility = load_manifest(tmp_path).compatibility
    assert compatibility.status == "unverified"
    assert compatibility.games == compatibility.sources == compatibility.artifacts == ()


def test_source_fingerprint_is_path_independent_and_covers_inputs(tmp_path):
    first = tmp_path / "one"
    second = tmp_path / "elsewhere" / "two"
    (first / "src").mkdir(parents=True)
    (first / "bridge").mkdir()
    _manifest(first)
    (first / "src" / "plugin.py").write_text("VALUE = 1\n")
    (first / "bridge" / "mod.cs").write_text("class Mod {}\n")
    (first / "pyproject.toml").write_text("[build-system]\n")
    (first / "uv.lock").write_text("version = 1\n")
    shutil.copytree(first, second)

    left = source_fingerprint(first)
    right = source_fingerprint(second)
    assert left.sha256 == right.sha256
    assert {item.path for item in left.files} >= {
        "vidyagym.yaml",
        "src/plugin.py",
        "bridge/mod.cs",
        "pyproject.toml",
        "uv.lock",
    }
    (second / "bridge" / "mod.cs").write_text("class Changed {}\n")
    assert source_fingerprint(second).sha256 != left.sha256


def test_game_and_artifact_fingerprints_use_available_signals(tmp_path):
    game = tmp_path / "steamapps" / "common" / "Test"
    managed = game / "Test_Data" / "Managed"
    managed.mkdir(parents=True)
    executable = game / "Test.exe"
    executable.write_bytes(b"MZ" + b"\0" * 64)
    assembly = managed / "Assembly-CSharp.dll"
    assembly.write_bytes(b"managed")
    (game.parent.parent / "appmanifest_42.acf").write_text(
        '"AppState" { "appid" "42" "buildid" "9001" }\n'
    )

    value = game_fingerprint(
        game, platform="windows", steam_app=42, executable="Test.exe"
    )
    assert value.steam_build_id == "9001"
    assert value.executable and value.executable.path == "Test.exe"
    assert value.managed_assemblies[0].path.endswith("Assembly-CSharp.dll")

    package = tmp_path / "package"
    (package / "bridge" / "out").mkdir(parents=True)
    artifact = package / "bridge" / "out" / "mod.dll"
    artifact.write_bytes(b"artifact")
    _manifest(
        package,
        "install: {from: bridge/out/*.dll, to: mods/}\n",
    )
    assert artifact_fingerprints(package)[0].path == "bridge/out/mod.dll"


def test_games_fingerprint_cli_is_json_and_read_only(tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    (game / "Game.exe").write_bytes(b"MZ" + b"\0" * 64)
    _manifest(tmp_path, f"game_dir: [{game}]\nlaunch: [{game / 'Game.exe'}]\n")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = CliRunner().invoke(
        app, ["games", "fingerprint", str(tmp_path), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)["sha256"]) == 64
    assert before == {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
