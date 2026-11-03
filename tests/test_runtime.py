"""`vidyagym runtime check/setup` against a fake CrossOver whose tools create the same files."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from vidyagym.host import HostError, HostServer
from vidyagym.launch import runtime
from vidyagym.launch.game import expand_command
from vidyagym.launch.launchers import CrossOverLauncher
from vidyagym.package.manifest import load_manifest

CXBOTTLE = """#!/bin/sh
echo "cxbottle $*" >> "$FAKE_CX_LOG"
mkdir -p "$VIDYAGYM_CROSSOVER_BOTTLES/$2/drive_c"
"""

WINE = r"""#!/bin/sh
echo "wine $*" >> "$FAKE_CX_LOG"
steam="$VIDYAGYM_CROSSOVER_BOTTLES/$2/drive_c/Program Files (x86)/Steam"
case "$3" in
  *SteamSetup.exe) mkdir -p "$steam" && touch "$steam/steam.exe" ;;
  *steam.exe)
    mkdir -p "$steam/config"
    printf '"users"\n{\n\t"7656"\n\t{\n\t\t"AccountName"\t\t"me"\n\t}\n}\n' \
      > "$steam/config/loginusers.vdf" ;;
esac
"""

MANIFEST = """\
id: cs2-aim
platform: windows
port: 7790
steam_app: 730
launch: ["{game_dir}/game/bin/win64/cs2.exe", "-insecure"]
tasks:
  duel: beat the bot
"""


def tool(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def fake_cx(tmp_path, monkeypatch):
    bin_dir = tmp_path / "CrossOver.app/Contents/SharedSupport/CrossOver/bin"
    bin_dir.mkdir(parents=True)
    tool(bin_dir / "cxbottle", CXBOTTLE)
    tool(bin_dir / "wine", WINE)
    log = tmp_path / "cx.log"
    monkeypatch.setenv("FAKE_CX_LOG", str(log))
    monkeypatch.setenv("VIDYAGYM_CROSSOVER_APP", str(tmp_path / "CrossOver.app"))
    monkeypatch.setenv("VIDYAGYM_CROSSOVER_BOTTLES", str(tmp_path / "Bottles"))
    monkeypatch.setenv("VIDYAGYM_LAUNCHER", "crossover")
    installer = tmp_path / "SteamSetup.exe"
    installer.write_bytes(b"MZ")
    monkeypatch.setattr(runtime, "STEAM_SETUP_URL", installer.as_uri())
    library = tmp_path / "MacSteam"
    (library / "steamapps/common/CS2").mkdir(parents=True)
    monkeypatch.setattr(
        runtime,
        "_steam_games",
        lambda: [
            {
                "store": "steam",
                "appid": "730",
                "name": "Counter-Strike 2",
                "path": str(library / "steamapps/common/CS2"),
            }
        ],
    )
    cx = CrossOverLauncher()
    login = cx.to_host_path(cx.steam_dir) / "config" / "loginusers.vdf"
    monkeypatch.setattr(runtime, "steam_running", lambda cx: login.is_file())
    monkeypatch.setattr(runtime, "ensure_session", lambda cx: None)
    package = tmp_path / "workspace" / "vidyagym-cs2-aim"
    package.mkdir(parents=True)
    (package / "vidyagym.yaml").write_text(MANIFEST)
    return {"log": log, "library": library, "package": package, "cx": cx}


def missing(report) -> list[str]:
    return [check.name for check in report.failed()]


def test_check_lists_each_missing_step_with_its_fix(fake_cx):
    steps = runtime.check(load_manifest(fake_cx["package"]))
    assert missing(steps) == ["bottle", "steam", "login", "library"]
    assert all("vidyagym runtime setup" in check.fix for check in steps.failed())


def test_setup_does_what_is_missing_once(fake_cx):
    manifest = load_manifest(fake_cx["package"])
    lines: list[str] = []
    steps = runtime.setup(manifest, log=lines.append, login_timeout=10)
    assert missing(steps) == [], lines
    assert any(line.startswith("ACTION NEEDED: log into Steam") for line in lines)
    calls = fake_cx["log"].read_text().splitlines()
    assert calls[0].startswith(
        "cxbottle --bottle VidyaGym --create --template win10_64"
    )
    assert any("SteamSetup.exe /S" in c for c in calls)
    cx = fake_cx["cx"]
    folders = (
        cx.to_host_path(cx.steam_dir) / "steamapps/libraryfolders.vdf"
    ).read_text()
    assert cx.windows_path(fake_cx["library"]).replace("\\", "\\\\") in folders

    before = fake_cx["log"].read_text()
    assert missing(runtime.setup(manifest, log=lines.append)) == []
    assert fake_cx["log"].read_text() == before


def test_steam_placeholder_runs_the_bottles_steam(fake_cx):
    cx = fake_cx["cx"]
    command = cx.wrap(
        expand_command(
            ["{steam}", "-applaunch", "730"], game_dir=None, port=1, steam=cx.steam_exe
        )
    )
    assert command[1:4] == [
        "--bottle",
        "VidyaGym",
        r"C:\Program Files (x86)\Steam\steam.exe",
    ]
    assert os.path.basename(command[0]) == "wine"


def test_bottle_session_tells_live_processes_from_orphans(tmp_path, monkeypatch):
    cx = CrossOverLauncher(bottles_dir=tmp_path)
    cx.bottle_path().mkdir()
    root = tmp_path / "server"
    root.mkdir()
    monkeypatch.setattr(runtime, "server_dir", lambda cx: root)
    replies = {
        ("-t", "+d", str(root)): ["10", "20", "30"],
        ("-t", str(root / "lock")): ["10"],
        ("-U", "-a", "-p", "10,20,30", "-F", "pdn"): [
            "p10", "f8", "d0xserver", "f9", "d0xserver2",
            "p20", "f12", "d0xa", "n->0xserver2",
            "p30", "f12", "d0xb", "n->(none)",
        ],
    }
    monkeypatch.setattr(runtime, "_lsof", lambda *args: replies.get(args, []))
    assert runtime.bottle_session(cx) == runtime.Session(10, [20], [30])
    replies[("-t", str(root / "lock"))] = []
    assert runtime.bottle_session(cx) == runtime.Session(None, [], [10, 20, 30])


def test_ensure_session_clears_orphans_and_detaches_the_server(tmp_path, monkeypatch):
    cx = CrossOverLauncher(app=tmp_path / "CrossOver.app", bottles_dir=tmp_path)
    states = iter([runtime.Session(None, [], [30, 31]), runtime.Session(40, [], [])])
    current = {"s": next(states)}
    monkeypatch.setattr(runtime, "bottle_session", lambda cx: current["s"])
    killed: list[int] = []
    monkeypatch.setattr(runtime.os, "kill", lambda pid, sig: killed.append(pid))
    started: list[tuple[list[str], dict]] = []

    def popen(command, **kwargs):
        started.append((command, kwargs))
        current["s"] = next(states)

    monkeypatch.setattr(runtime.subprocess, "Popen", popen)
    assert runtime.ensure_session(cx).server == 40
    assert killed == [30, 31]
    [(command, kwargs)] = started
    assert command == [str(cx.wineserver), "-p"]
    assert kwargs["start_new_session"] is True
    assert kwargs["env"]["WINEPREFIX"] == str(cx.bottle_path())


def test_ensure_steam_does_not_start_a_second_steam(tmp_path, monkeypatch):
    cx = CrossOverLauncher(bottles_dir=tmp_path)
    monkeypatch.setattr(runtime, "ensure_session", lambda cx: None)
    monkeypatch.setattr(runtime, "steam_running", lambda cx: True)
    monkeypatch.setattr(
        runtime.subprocess, "Popen", lambda *a, **k: pytest.fail("started Steam again")
    )
    runtime.ensure_steam(cx)


def test_host_runtime_setup_needs_approval(fake_cx):
    workspace = fake_cx["package"].parent
    refused = HostServer(workspace, approve=lambda *_: False, log=lambda _: None)
    with pytest.raises(HostError, match="not approved"):
        refused.runtime_setup("cs2-aim")
    assert not fake_cx["log"].exists()
    approved = HostServer(workspace, approve=lambda *_: True, log=lambda _: None)
    assert approved.runtime_check("cs2-aim")["ok"] is False
    assert approved.runtime_setup("cs2-aim")["ok"] is True
