"""The launch guard leaves the user's game install and settings as they were."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from vidyagym.gym.qualification.runner import _game_untouched
from vidyagym.package.manifest import load_manifest
from vidyagym.paths import games_dir
from vidyagym.runtime.launch import guard as guard_module
from vidyagym.runtime.launch.game import Game, stop_leftovers
from vidyagym.runtime.launch.guard import Guard, protected_dirs, summary


def make_game(root: Path) -> Path:
    game = root / "Game"
    (game / "cfg").mkdir(parents=True)
    (game / "cfg" / "video.txt").write_text("fullscreen 1\n")
    (game / "cfg" / "keys.txt").write_text("bind w forward\n")
    (game / "big.pak").write_bytes(b"x" * 64)
    return game


def test_restore_undoes_changes_and_keeps_allowed_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(guard_module, "SMALL", 32)
    game = make_game(tmp_path)
    settings = tmp_path / "userdata" / "730"
    settings.mkdir(parents=True)
    (settings / "convars.vcfg").write_text("sensitivity 1.25\n")
    guard = Guard.take(tmp_path / "g", [game, settings], game, ["logs/*"])

    os.utime(game / "cfg" / "video.txt", (1, 1))
    (game / "cfg" / "video.txt").write_text("windowed 640x360\n")
    (game / "cfg" / "keys.txt").unlink()
    (game / "steam_appid.txt").write_text("730")
    (game / "new").mkdir()
    (game / "new" / "x.cfg").write_text("x")
    (game / "logs").mkdir()
    (game / "logs" / "run.log").write_text("hello")
    (game / "big.pak").write_bytes(b"y" * 64)
    (settings / "convars.vcfg").write_text("cl_drawhud 0\n")

    report = guard.restore(settle=0)

    assert (game / "cfg" / "video.txt").read_text() == "fullscreen 1\n"
    assert (game / "cfg" / "keys.txt").read_text() == "bind w forward\n"
    assert (settings / "convars.vcfg").read_text() == "sensitivity 1.25\n"
    assert not (game / "steam_appid.txt").exists()
    assert not (game / "new").exists()
    assert (game / "logs" / "run.log").read_text() == "hello"
    assert report["unrestorable"] == [str(game / "big.pak")]
    assert str(game / "logs" / "run.log") in report["allowed"]
    assert len(report["restored"]) == 3 and len(report["removed"]) == 2
    assert not (tmp_path / "g").exists()
    assert "NOT undone" in summary(report)


def test_untouched_game_reports_nothing(tmp_path):
    game = make_game(tmp_path)
    report = Guard.take(tmp_path / "g", [game], game).restore(settle=0)
    assert not any(report.values())
    assert summary(report) == "game files untouched"
    assert _game_untouched(report).status.value == "passed"
    assert _game_untouched({**report, "unrestorable": ["a"]}).status.value == "failed"
    assert _game_untouched(None).status.value == "skipped"


def write_package(root: Path, game: Path, script: str, extra: str = "") -> Path:
    package = root / "pkg"
    package.mkdir()
    (package / "writer.py").write_text(script)
    (package / "vidyagym.yaml").write_text(f"""\
id: writer
platform: any
game_dir: ["{game}"]
launch: ["{{python}}", "writer.py", "{{game_dir}}"]
port: 47123
{extra}tasks:
  main: touch the game
""")
    return package


SCRIPT = """\
import pathlib, sys, time
game = pathlib.Path(sys.argv[1])
(game / "cfg" / "video.txt").write_text("hacked\\n")
(game / "cfg" / "autoexec.cfg").write_text("sv_cheats 1\\n")
(game / "logs").mkdir(exist_ok=True)
(game / "logs" / "console.log").write_text("ok\\n")
(game / "done").write_text("")
time.sleep(60)
"""


def wait_for(path: Path) -> None:
    import time

    deadline = time.monotonic() + 20
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists()


def test_launch_and_stop_restore_the_game(tmp_path):
    game = make_game(tmp_path)
    manifest = load_manifest(
        write_package(tmp_path, game, SCRIPT, 'game_writes: ["logs/*"]\n')
    )
    assert protected_dirs(manifest, game) == [game.resolve()]
    handle = Game(manifest).launch()
    wait_for(game / "done")
    handle.stop()
    assert (game / "cfg" / "video.txt").read_text() == "fullscreen 1\n"
    assert not (game / "cfg" / "autoexec.cfg").exists()
    assert not (game / "done").exists()
    assert (game / "logs" / "console.log").exists()
    assert handle.guard_report and not handle.guard_report["unrestorable"]


def test_games_left_running_are_restored_by_a_later_process(tmp_path):
    if sys.platform == "win32":
        return
    game = make_game(tmp_path)
    manifest = load_manifest(write_package(tmp_path, game, SCRIPT))
    Game(manifest).launch()
    wait_for(game / "done")
    assert list(games_dir().glob("writer-*.guard"))
    stop_leftovers("writer")
    assert (game / "cfg" / "video.txt").read_text() == "fullscreen 1\n"
    assert not (game / "cfg" / "autoexec.cfg").exists()
    assert not list(games_dir().glob("writer-*.guard"))


def test_guard_prioritizes_mutable_configs_over_asset_object_blobs(tmp_path, monkeypatch):
    monkeypatch.setattr(guard_module, "BACKUP_LIMIT", 64)
    game = tmp_path / "minecraft"
    blob_dir = game / "assets" / "objects" / "00"
    blob_dir.mkdir(parents=True)
    for i in range(4):
        (blob_dir / f"{i:040x}").write_bytes(b"a" * 32)
    (game / "options.txt").write_text("fov:0.0\n")

    guard = Guard.take(tmp_path / "g", [game], game)
    os.utime(game / "options.txt", (1, 1))
    (game / "options.txt").write_text("fov:1.0\n")

    report = guard.restore(settle=0)
    assert (game / "options.txt").read_text() == "fov:0.0\n"
    assert report["unrestorable"] == []


def test_guard_skips_backing_up_immutable_media_assets_but_detects_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(guard_module, "BACKUP_LIMIT", 64)
    game = tmp_path / "cs2"
    (game / "content").mkdir(parents=True)
    for i in range(4):
        (game / "content" / f"tex_{i}.vtex_c").write_bytes(b"v" * 32)
        (game / "content" / f"pak_{i}.vpk").write_bytes(b"p" * 32)
    (game / "gameinfo.gi").write_text("searchpaths { }\n")

    guard = Guard.take(tmp_path / "g", [game], game)
    assert not (tmp_path / "g" / "backup" / "0" / "content" / "tex_0.vtex_c").exists()
    os.utime(game / "gameinfo.gi", (1, 1))
    (game / "gameinfo.gi").write_text("modified\n")
    (game / "content" / "tex_0.vtex_c").write_bytes(b"changed" * 10)

    report = guard.restore(settle=0)
    assert (game / "gameinfo.gi").read_text() == "searchpaths { }\n"
    assert report["unrestorable"] == [str(game / "content" / "tex_0.vtex_c")]


def test_guard_skips_backing_up_unity_bundles_and_soundbanks_but_detects_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(guard_module, "BACKUP_LIMIT", 64)
    game = tmp_path / "ror2"
    aa = game / "Risk of Rain 2_Data" / "StreamingAssets" / "aa"
    audio = game / "Risk of Rain 2_Data" / "StreamingAssets" / "Audio"
    aa.mkdir(parents=True)
    audio.mkdir(parents=True)
    for i in range(4):
        (aa / f"pack_{i}.bundle").write_bytes(b"b" * 32)
        (audio / f"bank_{i}.bnk").write_bytes(b"s" * 32)
    (game / "doorstop_config.ini").write_text("enabled=true\n")

    guard = Guard.take(tmp_path / "g", [game], game)
    assert not (tmp_path / "g" / "backup" / "0" / "Risk of Rain 2_Data" / "StreamingAssets" / "aa" / "pack_0.bundle").exists()
    assert not (tmp_path / "g" / "backup" / "0" / "Risk of Rain 2_Data" / "StreamingAssets" / "Audio" / "bank_0.bnk").exists()
    os.utime(game / "doorstop_config.ini", (1, 1))
    (game / "doorstop_config.ini").write_text("enabled=false\n")
    (aa / "pack_0.bundle").write_bytes(b"corrupted" * 10)

    report = guard.restore(settle=0)
    assert (game / "doorstop_config.ini").read_text() == "enabled=true\n"
    assert report["unrestorable"] == [str(aa / "pack_0.bundle")]


