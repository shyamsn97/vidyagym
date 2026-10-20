"""Offline checks that the vendored universal-modder subset imports, runs and stays read-only."""

import struct
import subprocess
import sys
from pathlib import Path

import pytest

from vidyagym.vendor import universal_modder
from vidyagym.vendor.universal_modder.um import kb, publish, scan

CLI = [sys.executable, "-m", "vidyagym.vendor.universal_modder.um"]


def make(root: Path, files: dict):
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())


def engine_of(tmp_path, files):
    make(tmp_path, files)
    hits, _ = scan.detect(scan.Index(tmp_path))
    return hits[0][0], hits[0][3]


def test_cli_lists_only_vendored_groups():
    out = subprocess.run(
        CLI + ["--help"], capture_output=True, text=True, check=True
    ).stdout
    for group in ("scan", "win", "backup", "publish", "kb"):
        assert group in out
    for group in ("fal", "sprite", "render3d", "video"):
        assert f"  {group} " not in out


def test_vendored_files_present():
    root = universal_modder.ROOT
    assert (root / "LICENSE").read_text().startswith("MIT License")
    for skill in (
        "game-recon",
        "reverse-engineering",
        "game-automation",
        "mashup-mods",
    ):
        assert (universal_modder.SKILLS / skill / "SKILL.md").exists()
    assert not (universal_modder.SKILLS / "mod-any-game" / "SKILL.md").exists()
    assert (
        universal_modder.SKILLS / "mod-any-game/references/engines/unity.md"
    ).exists()
    assert (root / "um/ps1/WinDrive.ps1").exists()


def test_unity_mono_and_version(tmp_path):
    key, det = engine_of(
        tmp_path,
        {
            "UnityPlayer.dll": b"MZ",
            "Game_Data/Managed/Assembly-CSharp.dll": b"MZ",
            "Game_Data/globalgamemanagers": b"\0" * 20 + b"2022.3.21f1\0" + b"\0" * 100,
            "Game_Data/app.info": "Studio\nCoolGame",
        },
    )
    assert key == "unity-mono"
    assert det["version"] == "2022.3.21f1" and det["product"] == "CoolGame"


def test_godot_pck(tmp_path):
    key, det = engine_of(
        tmp_path,
        {"game.exe": b"MZ", "game.pck": b"GDPC" + struct.pack("<4I", 2, 4, 2, 1)},
    )
    assert key == "godot" and det["version"].startswith("4.2.1")


def test_publish_check(tmp_path, capsys):
    fake_key = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123456789"
    ghidra_name = "FUN" + "_00401000"
    make(
        tmp_path / "mod",
        {
            "src/Mod.cs": f"int {ghidra_name}();\n// " + "Decompiled with ILSpy",
            "config.txt": fake_key,
        },
    )
    make(tmp_path / "game", {"data/big.bin": b"x" * 4096})
    (tmp_path / "mod" / "copied.bin").write_bytes(b"x" * 4096)
    assert publish.check(str(tmp_path / "mod"), str(tmp_path / "game")) == 1
    out = capsys.readouterr().out
    assert (
        "game file copied verbatim" in out
        and "GitHub token" in out
        and "Ghidra auto-name" in out
    )


def test_vendored_knowledge_is_valid_and_local():
    root = kb.local_root()
    assert root == universal_modder.KNOWLEDGE
    for p, _, _ in kb.notes(root):
        fails, _ = kb.check_note(p, root)
        assert not fails, (p, fails)
    idx, _ = kb.build_index(root)
    assert (root / "INDEX.md").read_text() == idx
    assert kb.search(root, ["terraria"])


@pytest.mark.parametrize(
    "args",
    [
        ["kb", "new", "--title", "x"],
        ["kb", "index"],
        ["kb", "pr", "knowledge/README.md", "--yes"],
    ],
)
def test_kb_writes_are_disabled(args):
    r = subprocess.run(CLI + args, capture_output=True, text=True)
    assert r.returncode == 1 and "read-only vendored copy" in r.stderr
