"""Launch methods (native, *-steam, steam), local instances, and game discovery."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from typer.testing import CliRunner

from vidyagym.cli import app
from vidyagym.gym.env import with_frame
from vidyagym.package.manifest import Manifest, Platform, load_manifest, parse_resolution
from vidyagym.paths import games_dir
from vidyagym.runtime.host import HostServer, LocalHost, RemoteHost, auto_approve
from vidyagym.runtime.launch import game as game_module
from vidyagym.runtime.launch import methods, runtime
from vidyagym.runtime.launch.game import Game, LaunchError, _running
from vidyagym.runtime.launch.launchers import UnsupportedPlatform
from vidyagym.vendor.universal_modder.um import scan as um_scan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

ENV_SCRIPT = """\
import json, os, pathlib, sys, time
out = pathlib.Path(sys.argv[1])
keys = ["SteamAppId", "SteamGameId", "VIDYAGYM_BRIDGE_PORT"]
out.write_text(json.dumps({"env": {k: os.environ.get(k) for k in keys}, "argv": sys.argv[2:]}))
time.sleep(60)
"""


def manifest(**fields) -> Manifest:
    base = {"id": "m", "platform": "any", "port": 1, "tasks": {"a": "b"}}
    return Manifest.model_validate({**base, **fields})


@pytest.fixture
def steam_here(monkeypatch, tmp_path):
    """A Steam client "installed" here that never needs starting."""

    exe = tmp_path / "steam-client"
    exe.write_text("")
    monkeypatch.setattr(runtime, "native_steam_exe", lambda: str(exe))
    started = []
    monkeypatch.setattr(runtime, "ensure_native_steam", lambda: started.append(True))
    return started


def env_package(tmp_path: Path, extra: str = "", argv: str = "") -> Path:
    game = tmp_path / "Game"
    game.mkdir()
    package = tmp_path / "ws" / "pkg"
    package.mkdir(parents=True)
    (package / "envgame.py").write_text(ENV_SCRIPT)
    (package / "vidyagym.yaml").write_text(f"""\
id: envgame
platform: any
game_dir: ["{game}"]
launch: ["{{python}}", "envgame.py", "{tmp_path / 'env.json'}"{argv}]
port: 47124
steam_app: 4242
{extra}tasks:
  main: x
""")
    return package


def read_env(tmp_path: Path) -> dict:
    path = tmp_path / "env.json"
    deadline = time.monotonic() + 20
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- choosing


def test_steam_games_recommend_steam_env_then_plain_then_client(steam_here, tmp_path):
    m = manifest(steam_app=730, launch=["{game_dir}/game"], game_dir=[str(tmp_path)])
    found = {c.name: c for c in methods.choices(m, Platform.MACOS)}
    assert found["native-steam"].available and "SteamAppId=730" in found["native-steam"].reason
    assert found["native"].available and found["steam"].available
    assert not found["proton-steam"].available
    assert methods.recommended(m, Platform.MACOS).name == "native-steam"

    assert methods.recommended(manifest(launch=["x"]), Platform.MACOS).name == "native"
    no_launch = methods.choices(manifest(steam_app=730, game_dir=[str(tmp_path)]), Platform.MACOS)
    assert [c.name for c in no_launch if c.available] == ["steam"]
    assert "no launch command" in next(c for c in no_launch if c.name == "native").reason


def test_resolve_by_method_launcher_alias_and_errors(steam_here, monkeypatch):
    monkeypatch.delenv("VIDYAGYM_LAUNCHER", raising=False)
    m = manifest(steam_app=730, launch=["x"], platform="macos")
    assert methods.resolve(m, host=Platform.MACOS).name == "native-steam"
    assert methods.resolve(m, "native", host=Platform.MACOS).name == "native"
    assert methods.resolve(m, launcher="native", host=Platform.MACOS).name == "native-steam"
    monkeypatch.setenv("VIDYAGYM_LAUNCH_VIA", "native")
    assert methods.resolve(m, host=Platform.MACOS).name == "native"
    with pytest.raises(UnsupportedPlatform, match="unknown launch method"):
        methods.resolve(m, "warp", host=Platform.MACOS)
    with pytest.raises(LaunchError, match="proton"):
        methods.resolve(m, "proton", host=Platform.MACOS)
    with pytest.raises(LaunchError, match="no steam_app"):
        methods.resolve(manifest(launch=["x"]), "native-steam", host=Platform.MACOS)


def test_windows_game_on_linux_can_use_steams_own_proton(steam_here, monkeypatch, tmp_path):
    monkeypatch.setenv("VIDYAGYM_UMU_RUN", "no-such-umu")
    m = manifest(platform="windows", steam_app=730, launch=["x"], game_dir=[str(tmp_path)])
    found = {c.name: c for c in methods.choices(m, Platform.LINUX)}
    assert not found["proton-steam"].available and "umu" in found["proton-steam"].reason
    assert found["steam"].available
    assert methods.recommended(m, Platform.LINUX).name == "steam"


# --------------------------------------------------------------------------- launching


def test_steam_env_method_sets_app_id_and_plain_does_not(tmp_path, steam_here):
    package = load_manifest(env_package(tmp_path))
    handle = Game(package, via="native-steam").launch(args=["--fast"])
    try:
        seen = read_env(tmp_path)
    finally:
        handle.stop()
    assert seen["env"]["SteamAppId"] == seen["env"]["SteamGameId"] == "4242"
    assert seen["argv"] == ["--fast"]
    assert steam_here == [True]
    state = json.loads((games_dir() / "envgame-47124.run.json").read_text())
    assert state["method"] == "native-steam" and state["command"][-1] == "--fast"
    assert state["state"] == "CLEAN" and state["run_id"]

    (tmp_path / "env.json").unlink()
    handle = Game(package, via="native").launch()
    try:
        assert read_env(tmp_path)["env"]["SteamAppId"] is None
    finally:
        handle.stop()
    assert steam_here == [True]


def test_steam_client_method_adopts_and_stops_the_game(tmp_path, steam_here, monkeypatch):
    package_dir = env_package(tmp_path, "ready_timeout_s: 15\n")
    fake = tmp_path / "Game" / "fakegame.sh"
    fake.write_text("#!/bin/sh\nsleep 60\n")
    fake.chmod(0o755)
    starter = (
        "import subprocess, sys; "
        f"subprocess.Popen([{str(fake)!r}], start_new_session=True)"
    )
    monkeypatch.setattr(
        game_module,
        "steam_client_command",
        lambda manifest, launcher, args=(): [sys.executable, "-c", starter],
    )
    handle = Game(load_manifest(package_dir), via="steam").launch()
    assert handle.adopted and _running(handle.pid)
    assert "adopted" in (games_dir() / "envgame-47124.pid").read_text()
    with pytest.raises(LaunchError, match="already running"):
        Game(load_manifest(package_dir), via="steam").launch()
    handle.stop()
    assert not _running(handle.pid)


def test_local_host_start_status_logs_stop(tmp_path, steam_here):
    package_dir = env_package(tmp_path)
    local = LocalHost(package_dir.parent)
    started = local.start("envgame", via="native", args=["x"])
    assert started["instance"] == "envgame-47124" and started["method"] == "native"
    read_env(tmp_path)
    assert local.status("envgame-47124")["alive"]
    assert "envgame-47124" in [i["instance"] for i in local.instances()["instances"]]
    assert local.logs("envgame-47124")["instance"] == "envgame-47124"
    stopped = local.stop("envgame-47124")
    assert stopped["stopped"] == started["pid"] and stopped["guard"] is not None
    assert not local.status("envgame-47124")["alive"]


def test_host_service_methods_launch_via_args_window_and_scan_limits(tmp_path, steam_here):
    package_dir = env_package(tmp_path, argv=', "{width}x{height}"')
    server = HostServer(package_dir.parent, approve=auto_approve, log=lambda m: None).start()
    try:
        client = RemoteHost(server.url, server.token)
        listed = client.methods("envgame")
        assert listed["recommended"] == "native-steam"
        reply = client.start("envgame", via="native", args=["--windowed"])
        assert reply["method"] == "native" and reply["command"][-1] == "--windowed"
        assert read_env(tmp_path)["argv"] == ["1280x720", "--windowed"]
        stopped = client.stop(reply["instance"])
        assert stopped["terminal_state"] == "CLEAN" and not stopped["alive"]
        (tmp_path / "env.json").unlink()
        reply = client.start("envgame", via="native", window="1024x576")
        assert read_env(tmp_path)["argv"] == ["1024x576"]
        client.stop(reply["instance"])
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        with pytest.raises(LaunchError, match="403"):
            client.scan(str(elsewhere))
        assert client.scan(str(tmp_path / "Game"))["path"] == str(tmp_path / "Game")
    finally:
        server.stop()


# --------------------------------------------------------------------------- resolution


def test_resolution_parses_and_fills_the_launch_command(tmp_path):
    assert parse_resolution("1920x1080") == (1920, 1080)
    assert parse_resolution((640, 360)) == (640, 360)
    for bad in ("1920", "0x10", "10 x 10", (0, 5)):
        with pytest.raises(ValueError):
            parse_resolution(bad)
    with pytest.raises(ValueError):
        manifest(window="big")
    m = load_manifest(env_package(tmp_path, argv=', "-w", "{width}", "-h", "{height}"'))
    assert Game(m, via="native").command(1)[-4:] == ["-w", "1280", "-h", "720"]
    assert Game(m, via="native", window="800x600").command(1)[-4:] == ["-w", "800", "-h", "600"]
    with pytest.raises(LaunchError, match="window"):
        Game(m, via="native", window="huge")


def test_frame_from_manifest_and_per_environment(tmp_path):
    from vidyagym import SimplePlugin
    from vidyagym.schemas import AdapterConfig

    package = env_package(tmp_path, extra="frame: 320x180\n")
    space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, shape=(8, 8, 3), dtype=np.uint8),
            "state": gym.spaces.Box(0, 1, shape=(1,)),
        }
    )
    plugin = SimplePlugin.from_manifest(
        package, observation_space=space, action_space=gym.spaces.Discrete(2), tasks={"main": object}
    )
    config = AdapterConfig(game="envgame", task="main")
    adapter = plugin.create_adapter(config)
    assert adapter.observation_space["pixels"].shape == (180, 320, 3)
    assert "state" in adapter.observation_space.spaces
    wide = plugin.create_adapter(config.model_copy(update={"options": {"frame": "640x360"}}))
    assert wide.observation_space["pixels"].shape == (360, 640, 3)
    assert with_frame(space, None) is space


# --------------------------------------------------------------------------- discovery


MACHO = b"\xcf\xfa\xed\xfe" + b"\x0c\x00\x00\x01" + b"\0" * 4 + (2).to_bytes(4, "little")


@pytest.fixture
def steam_library(tmp_path, monkeypatch):
    root = tmp_path / "Steam"
    apps = root / "steamapps"
    game = apps / "common" / "Fake Game 2"
    bundle = game / "FakeGame2.app" / "Contents"
    (bundle / "MacOS").mkdir(parents=True)
    (bundle / "MacOS" / "Fake Game 2").write_bytes(MACHO + b"\0" * 4096)
    (bundle / "MacOS" / "CrashReporter").write_bytes(MACHO + b"\0" * 8192)
    import plistlib

    (bundle / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": "Fake Game 2"}))
    (apps / "appmanifest_4242.acf").write_text(
        '"AppState"\n{\n\t"appid"\t\t"4242"\n\t"name"\t\t"Fake Game 2"\n'
        '\t"installdir"\t\t"Fake Game 2"\n}\n'
    )
    monkeypatch.setattr(um_scan, "steam_roots", lambda: [root])
    monkeypatch.setattr(um_scan, "is_mac", lambda: True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "user"))
    (tmp_path / "user" / "Library/Application Support/FakeGame2").mkdir(parents=True)
    return game


def test_scan_finds_app_id_bundle_executable_and_compact_settings(steam_library, steam_here):
    from vidyagym.builder.discovery import list_games, scan_game

    assert [g["appid"] for g in list_games()] == ["4242"]
    report = scan_game("fake game 2")
    assert report["appid"] == "4242" and report["platform"] == "macos"
    assert report["executable"] == "FakeGame2.app/Contents/MacOS/Fake Game 2"
    assert report["settings_dirs"] == ["~/Library/Application Support/FakeGame2"]
    assert {m["method"] for m in report["launch_methods"]} == set(methods.BY_NAME)


def test_new_from_game_fills_the_manifest(steam_library, steam_here, tmp_path, monkeypatch):
    monkeypatch.setattr(methods, "host_os", lambda: Platform.MACOS)
    root = tmp_path / "pkg"
    result = CliRunner().invoke(app, ["new", "fake", "--dir", str(root), "--game", "Fake Game 2"])
    assert result.exit_code == 0, result.stdout
    m = load_manifest(root)
    assert m.steam_app == 4242 and m.platform is Platform.MACOS
    assert m.game_dir == []
    assert m.find_game_dir() == steam_library
    assert Game(m).game_dir == steam_library
    assert m.launch == ["{game_dir}/FakeGame2.app/Contents/MacOS/Fake Game 2"]
    assert m.settings_dirs == ["~/Library/Application Support/FakeGame2"]
    assert m.launch_via == "native-steam" and m.display_name == "Fake Game 2"
    missing = CliRunner().invoke(app, ["new", "nope", "--dir", str(tmp_path / "n"), "--game", "zzz"])
    assert missing.exit_code == 1 and "no installed game" in missing.output


def test_known_games_skip_sequels():
    assert um_scan.known_game("slay the spire") is not None
    assert um_scan.known_game("slay the spire 2") is not None
    assert um_scan.known_game("slay the spire 2") != um_scan.known_game("slay the spire")
    assert um_scan.known_game("slay the spire 3") is None
    assert um_scan.known_game("terraria: journey's end") is not None


def test_symlinked_steam_root_stays_portable(tmp_path, monkeypatch):
    from vidyagym.package.scaffold import portable_path

    vol_steam = tmp_path / "modal_volume" / "Steam"
    (vol_steam / "steamapps" / "common" / "CS2").mkdir(parents=True)
    home = tmp_path / "home"
    (home / ".local" / "share").mkdir(parents=True)
    (home / ".steam").mkdir(parents=True)
    (home / ".local" / "share" / "Steam").symlink_to(vol_steam)
    (home / ".steam" / "steam").symlink_to(vol_steam)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(um_scan, "is_windows", lambda: False)
    monkeypatch.setattr(um_scan, "is_wsl", lambda: False)
    monkeypatch.setattr(um_scan, "is_mac", lambda: False)
    monkeypatch.setattr(um_scan, "steam_registry_root", lambda: None)

    roots = um_scan.steam_roots()
    assert roots == [home / ".local" / "share" / "Steam"]
    assert (
        portable_path(str(roots[0] / "steamapps" / "common" / "CS2"))
        == "~/.local/share/Steam/steamapps/common/CS2"
    )
    assert (
        portable_path(str(vol_steam / "steamapps" / "common" / "CS2"))
        == "~/.local/share/Steam/steamapps/common/CS2"
    )


def test_local_game_context_manager_cleans_up_on_error(tmp_path):
    package = load_manifest(env_package(tmp_path))
    with pytest.raises(RuntimeError, match="boom"):
        with Game(package, via="native").launch() as handle:
            assert handle.alive()
            raise RuntimeError("boom")
    assert not handle.alive()
    assert handle.guard is None


def test_launch_refuses_duplicate_and_wedged_processes(tmp_path, monkeypatch):
    from vidyagym.runtime.launch import game as game_mod

    package = load_manifest(env_package(tmp_path))
    g = Game(package, via="native")

    monkeypatch.setattr(game_mod, "game_processes", lambda _dir: [99999])
    monkeypatch.setattr(game_mod, "_is_wedged", lambda _pid: False)
    with pytest.raises(LaunchError, match="already running"):
        g.launch()

    # An unkillable macOS UEs process must block relaunch until reboot.
    monkeypatch.setattr(game_mod, "_is_wedged", lambda _pid: True)
    with pytest.raises(LaunchError, match="reboot is required"):
        g.launch()


def test_stop_local_reports_wedged_process_and_keeps_pidfile(tmp_path, monkeypatch):
    from vidyagym.runtime.launch import game as game_mod

    pidfile = game_mod.state_file("wedgedgame", 7777, "pid")
    pidfile.write_text("99999", encoding="utf-8")
    monkeypatch.setattr(game_mod, "_stop_pid", lambda _pid, _adopted, _t: False)
    monkeypatch.setattr(game_mod, "_running", lambda _pid: True)
    monkeypatch.setattr(game_mod, "_is_wedged", lambda _pid: True)

    result = game_mod.stop_local("wedgedgame", 7777)
    assert result["alive"] is True
    assert result["wedged"] is True
    assert result["terminal_state"] == "REBOOT_REQUIRED"
    assert result["stopped"] is None
    assert pidfile.exists()
    assert game_mod.state_file("wedgedgame", 7777, "run.json").exists()
    pidfile.unlink()


@pytest.mark.parametrize("state", ["U", "UEs"])
def test_uninterruptible_process_states_require_reboot(state, monkeypatch):
    from vidyagym.runtime.launch import game as game_mod

    monkeypatch.setattr(game_mod, "_process_state", lambda _pid: state)
    assert game_mod._is_wedged(123)


def test_failed_stop_retains_guard_and_never_restores_while_alive(
    tmp_path, monkeypatch
):
    from vidyagym.runtime.launch import game as game_mod

    pidfile = game_mod.state_file("stubborn", 7788, "pid")
    pidfile.write_text("88888", encoding="utf-8")
    guard_path = game_mod.state_file("stubborn", 7788, "guard")
    guard_path.mkdir()
    (guard_path / "snapshot.json").write_text(
        json.dumps({"game_writes": [], "roots": []}), encoding="utf-8"
    )
    restored = []
    monkeypatch.setattr(game_mod, "_stop_pid", lambda *_args: False)
    monkeypatch.setattr(game_mod, "_running", lambda _pid: True)
    monkeypatch.setattr(game_mod, "_process_state", lambda _pid: "S")
    monkeypatch.setattr(
        game_mod.Guard,
        "restore",
        lambda self, settle=30: restored.append(self.path) or {},
    )

    result = game_mod.stop_local("stubborn", 7788)

    assert result["terminal_state"] == "STOP_FAILED"
    assert restored == []
    assert pidfile.exists() and guard_path.exists()
    run = json.loads(game_mod.state_file("stubborn", 7788, "run.json").read_text())
    assert run["state"] == "STOP_FAILED"


def test_platform_aware_discovery_finds_minecraft_prism_and_standalone_apps(
    tmp_path, monkeypatch
):
    import plistlib
    from vidyagym.builder import discovery

    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(um_scan, "all_games", lambda: [])
    monkeypatch.setattr(discovery, "host_os", lambda: Platform.MACOS)

    # Official macOS Minecraft data directory + Fabric jar
    mc = home / "Library/Application Support/minecraft"
    (mc / "versions/fabric-loader-0.19.5-26.3").mkdir(parents=True)
    (mc / "libraries").mkdir()
    (mc / "mods").mkdir()
    (mc / "mods/fabric-api.jar").write_bytes(b"PK\x03\x04")

    # PrismLauncher instance
    prism = home / "Library/Application Support/PrismLauncher/instances/parkour-pack"
    (prism / ".minecraft/mods").mkdir(parents=True)
    (prism / "instance.cfg").write_text("name=Parkour Pack\n", encoding="utf-8")

    # macOS ~/Applications: real game bundle vs Minecraft Launcher wrapper
    apps = home / "Applications"
    launcher_app = apps / "Minecraft.app/Contents"
    (launcher_app / "MacOS").mkdir(parents=True)
    (launcher_app / "MacOS/launcher").write_bytes(MACHO + b"\0" * 1024)
    (launcher_app / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.mojang.minecraftlauncher",
                "CFBundleExecutable": "launcher",
                "LSApplicationCategoryType": "public.app-category.games",
            }
        )
    )
    indie_app = apps / "CelesteClone.app/Contents"
    (indie_app / "MacOS").mkdir(parents=True)
    (indie_app / "MacOS/CelesteClone").write_bytes(MACHO + b"\0" * 1024)
    (indie_app / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "org.example.celesteclone",
                "CFBundleDisplayName": "Celeste Clone",
                "CFBundleExecutable": "CelesteClone",
                "LSApplicationCategoryType": "public.app-category.games",
            }
        )
    )

    games = discovery.list_games()
    names = [g["name"] for g in games]
    assert "Minecraft" in names
    assert "Minecraft (Parkour Pack)" in names
    assert "Celeste Clone" in names
    assert "Minecraft.app" not in names

    # Exact "minecraft" query ranks official install ahead of Prism instance
    hits = discovery.search_games("minecraft")
    assert [h["store"] for h in hits[:2]] == ["minecraft", "prism"]

    report = discovery.scan_game("Minecraft")
    assert report["name"] == "Minecraft"
    assert report["store"] == "minecraft"
    assert report["host_supported"] is True
    assert "host_support_error" not in report
    assert report["routes"][0]["playbook"] == "minecraft.md"

    cli = CliRunner().invoke(app, ["games", "search", "parkour"])
    assert cli.exit_code == 0, cli.stdout
    assert "Parkour Pack" in cli.stdout


@pytest.mark.parametrize(
    ("platform_val", "rel_mc"),
    [
        (Platform.LINUX, ".minecraft"),
        (Platform.WINDOWS, "AppData/Roaming/.minecraft"),
    ],
)
def test_platform_aware_discovery_linux_and_windows_minecraft_paths(
    tmp_path, monkeypatch, platform_val, rel_mc
):
    from vidyagym.builder import discovery

    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(um_scan, "all_games", lambda: [])
    monkeypatch.setattr(discovery, "host_os", lambda: platform_val)

    mc = home / rel_mc
    (mc / "versions").mkdir(parents=True)
    hits = discovery.search_games("Minecraft")
    assert len(hits) == 1
    assert hits[0]["store"] == "minecraft"
    assert Path(hits[0]["path"]) == mc


def test_game_processes_ignores_agents_shells_and_ancestors_but_matches_real_games(
    tmp_path, monkeypatch
):
    import os

    from vidyagym.runtime.launch import methods as methods_mod

    game_dir = tmp_path / "Counter-Strike Global Offensive"
    game_dir.mkdir()
    my_pid = os.getpid()
    parent_pid = 4000
    grandparent_pid = 3000

    fake_rows = [
        # Ancestor chain (e.g. coding agent whose prompt contains the full game_dir path)
        (grandparent_pid, 1, f"claude -p 'fix {game_dir}/game/bin/cs2'", "/usr/local/bin/claude"),
        (parent_pid, grandparent_pid, f"bash -c 'ls {game_dir}'", "/bin/bash"),
        (my_pid, parent_pid, "python -m pytest", "/usr/bin/python3"),
        # Unrelated non-game processes that happen to mention game_dir in argv
        (5001, 1, f"claude -p 'Loaded {game_dir}/game/bin/linuxsteamrt64/libengine2.so'", "/root/.local/bin/claude"),
        (5002, 1, f"grep -rn foo {game_dir}/game/csgo", "/usr/bin/grep"),
        (5003, 1, f"steam -applaunch 730 {game_dir}", "/usr/bin/steam"),
        (5004, 1, f"/bin/bash -c 'ls {game_dir}/game'", "/bin/bash"),
        # Real native game binary (matched via exe_path and/or unquoted command with spaces)
        (6001, 1, f"{game_dir}/game/bin/linuxsteamrt64/cs2 -insecure +map de_dust2", f"{game_dir}/game/bin/linuxsteamrt64/cs2"),
        # Real native game binary on macOS where exe_path is None and path has spaces
        (6002, 1, f"{game_dir}/Game.app/Contents/MacOS/Game -windowed", None),
        # Real Wine/Proton game launched via runtime wrapper with Windows Z:\ path
        (6003, 1, f"wine64 Z:{str(game_dir).replace('/', chr(92))}\\Game.exe -windowed", "/usr/bin/wine64"),
        # Real Java game launched via runtime wrapper
        (6004, 1, f"java -jar {game_dir}/desktop-1.0.jar", "/usr/bin/java"),
        # Real shell launcher script inside game_dir (e.g. cs2.sh)
        (6005, 1, f"/bin/sh {game_dir}/game/cs2.sh -windowed", "/bin/sh"),
    ]
    monkeypatch.setattr(methods_mod, "_list_processes", lambda: fake_rows)

    found = methods_mod.game_processes(game_dir)
    assert found == [6001, 6002, 6003, 6004, 6005]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group test")
def test_stop_pid_kills_surviving_child_in_process_group_after_leader_exits(tmp_path):
    import os
    import signal
    import subprocess
    import time

    from vidyagym.runtime.launch import game as game_mod

    child_pid_file = tmp_path / "child.pid"
    # Session leader exits immediately on SIGTERM, while its child ignores SIGTERM.
    script = f"""
import os, signal, subprocess, sys, time
child = subprocess.Popen([
    sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
])
open({str(child_pid_file)!r}, "w").write(str(child.pid))
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
time.sleep(60)
"""
    leader = subprocess.Popen(
        [sys.executable, "-c", script],
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    while not child_pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert child_pid_file.exists()
    child_pid = int(child_pid_file.read_text().strip())

    try:
        # _stop_pid must escalate to SIGKILL for the whole process group even after leader dies.
        assert game_mod._stop_pid(leader.pid, adopted=False, timeout=0.3) is True
        leader.wait(timeout=2)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        for p in (child_pid, leader.pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


