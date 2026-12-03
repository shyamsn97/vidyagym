"""Agent-neutral sandbox (workspace briefing, image tags, docker args) and platform detection."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from vidyagym.builder.sandbox import SandboxError
from vidyagym.builder.sandbox.run import (
    BEGIN,
    END,
    HOME_VOLUME,
    IMAGE,
    derived_dockerfile,
    docker_command,
    image_tag,
    prepare_workspace,
    run_sandbox,
)
from vidyagym.runtime.host import HostServer, RemoteHost, auto_approve
from vidyagym.runtime.launch import LaunchError
from vidyagym.runtime.launch.detect import classify_file, detect_game, host_info


def test_prepare_workspace_writes_briefing_and_skills(tmp_path):
    (tmp_path / "AGENTS.md").write_text("# My notes\n\nKeep this.\n")
    prepare_workspace(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text()
    assert text.startswith("# My notes\n\nKeep this.\n")
    assert text.count(BEGIN) == 1 and text.count(END) == 1
    assert "vidyagym platform --json" in text
    assert ".agents/skills/build-learning-environment/SKILL.md" in text
    assert (tmp_path / ".agents/skills/build-game-bridge/SKILL.md").is_file()
    assert (tmp_path / ".claude/skills/build-game-bridge/SKILL.md").is_file()
    assert (tmp_path / "CLAUDE.md").read_text() == "@AGENTS.md\n"

    (tmp_path / "AGENTS.md").write_text(text + "\nTrailing user note.\n")
    (tmp_path / "CLAUDE.md").write_text("my own claude file\n")
    prepare_workspace(tmp_path)
    again = (tmp_path / "AGENTS.md").read_text()
    assert again.count(BEGIN) == 1
    assert "Keep this." in again and "Trailing user note." in again
    assert (tmp_path / "CLAUDE.md").read_text() == "my own claude file\n"


def test_image_tag_is_stable_per_install_list():
    assert image_tag([]) == IMAGE
    codex = image_tag(["npm i -g @openai/codex"])
    assert codex.startswith(IMAGE + "-")
    assert codex == image_tag(["npm i -g @openai/codex"])
    assert codex != image_tag(["npm i -g @openai/codex", "pip install x"])
    dockerfile = derived_dockerfile(["npm i -g @openai/codex"])
    assert dockerfile.startswith(f"FROM {IMAGE}\nUSER root\n")
    assert "RUN npm i -g @openai/codex" in dockerfile
    assert dockerfile.rstrip().endswith("USER builder")


def test_docker_command_is_agent_neutral(tmp_path):
    args = docker_command(
        docker_path="docker",
        workspace=tmp_path,
        source=tmp_path / "src",
        image="vidyagym/builder:x-1234",
        host_port=9999,
        token="tok",
        host_os="macos",
        command=["bash", "-lc", "codex exec hi"],
        env=["OPENAI_API_KEY"],
    )
    joined = " ".join(args)
    assert f"{HOME_VOLUME}:/home/builder" in joined
    assert f"{tmp_path}:/workspace" in joined
    assert "VIDYAGYM_HOST_URL=http://host.docker.internal:9999" in joined
    assert "VIDYAGYM_HOST_OS=macos" in joined
    assert args[args.index("OPENAI_API_KEY") - 1] == "-e"
    assert args[-4:] == ["vidyagym/builder:x-1234", "bash", "-lc", "codex exec hi"]
    assert "claude" not in joined.lower()
    assert "-t" not in args
    assert "VIDYAGYM_INTERACTIVE" not in joined


def test_hands_off_by_default_and_interactive_on_request(tmp_path):
    prepare_workspace(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text()
    assert "## Mode: hands-off" in text and "Never ask the user" in text
    assert "Mode: interactive" not in text

    prepare_workspace(tmp_path, interactive=True)
    text = (tmp_path / "AGENTS.md").read_text()
    assert "## Mode: interactive" in text and "Mode: hands-off" not in text
    assert text.count(BEGIN) == 1

    args = docker_command(
        docker_path="docker",
        workspace=tmp_path,
        source=tmp_path / "src",
        image="img",
        host_port=1,
        token="t",
        host_os="macos",
        command=["bash"],
        ask_user=True,
    )
    assert args[args.index("VIDYAGYM_INTERACTIVE=1") - 1] == "-e"


def test_prompt_approval_is_rejected_for_interactive_sessions(tmp_path):
    with pytest.raises(SandboxError, match="--approve prompt"):
        run_sandbox(tmp_path, approve="prompt")


def test_headless_run_reports_unfinished_packages(tmp_path, monkeypatch):
    from vidyagym.package.scaffold import scaffold
    from vidyagym.builder.sandbox import run

    scaffold("demo", tmp_path / "vidyagym-demo")
    monkeypatch.setattr(run, "ensure_image", lambda *a, **k: IMAGE)
    monkeypatch.setattr(run, "docker", lambda: "docker")
    monkeypatch.setattr(run, "stage_source", lambda: tmp_path)
    monkeypatch.setattr(
        run, "docker_command", lambda **k: ["sh", "-c", "echo agent done"]
    )
    lines: list[str] = []
    code = run_sandbox(tmp_path, command="ignored", echo=lines.append)
    assert code == 1
    status = next(line for line in lines if "package check" in line)
    assert "vidyagym-demo: NOT OK (" in status and "qualification" in status
    log = next((tmp_path / ".vidyagym" / "runs").glob("*.log")).read_text()
    assert "agent done" in log and status in log


def _macho(filetype: int) -> bytes:
    return struct.pack("<IiiI", 0xFEEDFACF, 0, 0, filetype) + b"\0" * 64


def _fat(inner: bytes) -> bytes:
    offset = 4096
    header = struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(
        ">iiIII", 0, 0, offset, len(inner), 12
    )
    return header + b"\0" * (offset - len(header)) + inner


def test_classify_file_by_magic_bytes(tmp_path):
    cases = [
        ("Game.exe", b"MZ" + b"\0" * 64, "windows-exe"),
        ("helper.dll", b"MZ" + b"\0" * 64, None),
        ("game", b"\x7fELF" + b"\0" * 64, "linux-exe"),
        ("libfoo.so.1", b"\x7fELF" + b"\0" * 64, None),
        ("Game", _macho(2), "macos-exe"),
        ("libgame", _macho(6), None),
        ("Universal", _fat(_macho(2)), "macos-exe"),
        ("UniversalLib", _fat(_macho(6)), None),
        ("Main.class", b"\xca\xfe\xba\xbe\x00\x00\x00\x41" + b"\0" * 32, None),
        ("game.jar", b"PK\x03\x04", "jar"),
        ("readme.txt", b"hello", None),
    ]
    for name, data, kind in cases:
        (tmp_path / name).write_bytes(data)
        assert classify_file(tmp_path / name) == kind, name


def test_detect_game_picks_the_game_over_a_launcher(tmp_path):
    (tmp_path / "Launcher" / "Launcher.app" / "Contents" / "MacOS").mkdir(parents=True)
    (
        tmp_path / "Launcher" / "Launcher.app" / "Contents" / "MacOS" / "Launcher"
    ).write_bytes(_macho(2) + b"\0" * 50_000)
    (tmp_path / "Game").mkdir()
    (tmp_path / "Game" / "Game.exe").write_bytes(b"MZ" + b"\0" * 20_000)
    (tmp_path / "Game" / "Game_Data").mkdir()
    (tmp_path / "Game" / "Game_Data" / "globalgamemanagers").write_bytes(b"x")
    result = detect_game(tmp_path)
    assert result["platform"] == "windows"
    assert {c["platform"] for c in result["candidates"]} == {"windows", "macos"}
    assert "unity" in result["engine_hints"]


def test_detect_game_java_and_empty(tmp_path):
    (tmp_path / "versions").mkdir()
    (tmp_path / "versions" / "client.jar").write_bytes(b"PK\x03\x04" + b"\0" * 1000)
    assert detect_game(tmp_path)["platform"] == "any"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_game(empty)["platform"] is None
    with pytest.raises(FileNotFoundError):
        detect_game(tmp_path / "missing")


def test_detect_game_skips_assets_and_uses_bfs(tmp_path, monkeypatch):
    # Deep media tree alphabetically before `game/` must not starve `game/bin/cs2`
    # or open non-executable asset files.
    mat_dir = tmp_path / "content" / "materials"
    mat_dir.mkdir(parents=True)
    for i in range(25):
        (mat_dir / f"tex_{i}.tga").write_bytes(b"\x7fELF" + b"\0" * 64)
        (mat_dir / f"mat_{i}.vmat_c").write_bytes(b"\x7fELF" + b"\0" * 64)
    (tmp_path / "game" / "bin").mkdir(parents=True)
    (tmp_path / "game" / "bin" / "cs2").write_bytes(b"\x7fELF" + b"\0" * 4096)

    opened: list[str] = []
    real_open = Path.open

    def spy_open(self, *args, **kwargs):
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy_open)
    result = detect_game(tmp_path)
    assert result["platform"] == "linux"
    assert [e["path"] for e in result["evidence"]] == ["game/bin/cs2"]
    assert opened == ["cs2"]


def test_detect_game_prefers_native_linux_cs2_over_windows_importer(tmp_path, monkeypatch):
    from vidyagym.schemas import Platform

    monkeypatch.setattr("vidyagym.runtime.launch.detect.host_os", lambda: Platform.LINUX)
    (tmp_path / "game" / "bin" / "linuxsteamrt64").mkdir(parents=True)
    (tmp_path / "game" / "bin" / "linuxsteamrt64" / "cs2").write_bytes(
        b"\x7fELF" + b"\0" * 4096
    )
    (tmp_path / "game" / "bin" / "win64").mkdir(parents=True)
    (tmp_path / "game" / "bin" / "win64" / "source1import.exe").write_bytes(
        b"MZ" + b"\0" * 500_000
    )
    result = detect_game(tmp_path)
    assert result["platform"] == "linux"
    assert "source2" in result["engine_hints"]
    assert result["evidence"][0]["path"] == "game/bin/linuxsteamrt64/cs2"


def test_detect_game_ignores_native_crash_reporter_inside_windows_game(tmp_path, monkeypatch):
    from vidyagym.schemas import Platform

    monkeypatch.setattr("vidyagym.runtime.launch.detect.host_os", lambda: Platform.MACOS)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "crashpad_handler").write_bytes(_macho(2) + b"\0" * 4096)
    (tmp_path / "Game.exe").write_bytes(b"MZ" + b"\0" * 50_000)
    result = detect_game(tmp_path)
    assert result["platform"] == "windows"
    assert result["evidence"][0]["path"] == "Game.exe"


def test_host_service_platform_and_detect_endpoints(tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    (game / "Game.exe").write_bytes(b"MZ" + b"\0" * 100)
    package = tmp_path / "ws" / "vidyagym-detectme"
    package.mkdir(parents=True)
    (package / "vidyagym.yaml").write_text(
        f"id: detectme\nplatform: any\nport: 1\ntasks: {{a: b}}\ngame_dir: [{game}]\n"
    )
    server = HostServer(
        tmp_path / "ws", approve=auto_approve, log=lambda m: None
    ).start()
    try:
        client = RemoteHost(server.url, server.token)
        assert client.call("GET", "/platform")["os"] == host_info()["os"]
        detected = client.call("GET", "/detect/detectme")
        assert detected["platform"] == "windows"
        with pytest.raises(LaunchError, match="escapes"):
            client.call("GET", "/detect/detectme?path=../..")
        with pytest.raises(LaunchError, match="404"):
            client.call("GET", "/detect/unknown")
    finally:
        server.stop()


def test_platform_cli(tmp_path):
    from typer.testing import CliRunner

    from vidyagym.cli import app

    (tmp_path / "Game.exe").write_bytes(b"MZ" + b"\0" * 100)
    result = CliRunner().invoke(app, ["platform", "--path", str(tmp_path), "--json"])
    assert result.exit_code == 0
    assert '"platform": "windows"' in result.stdout
    host = CliRunner().invoke(app, ["platform"])
    assert host.exit_code == 0 and "Host:" in host.stdout


def test_dockerfile_installs_nothing_under_home():
    dockerfile = (Path(__file__).parents[1] / "vidyagym/builder/sandbox/Dockerfile").read_text()
    assert "/home/builder/.local" not in dockerfile
    assert "claude.ai/install.sh" not in dockerfile


def test_prepare_workspace_respects_selected_harness(tmp_path):
    from vidyagym.builder.harnesses import ClaudeCodeHarness

    prepare_workspace(tmp_path, harnesses=[ClaudeCodeHarness()])
    agents = (tmp_path / "AGENTS.md").read_text()
    assert ".claude/skills/build-learning-environment/SKILL.md" in agents
    assert ".agents/skills/" not in agents


def test_run_sandbox_timeout_and_stream_json_telemetry(tmp_path, monkeypatch):
    import json
    import sys

    from vidyagym.builder.harnesses import ClaudeCodeHarness
    from vidyagym.builder.sandbox import run
    from vidyagym.builder.steps import extract_run_telemetry

    monkeypatch.setattr(run, "ensure_image", lambda *a, **k: IMAGE)
    monkeypatch.setattr(run, "docker", lambda: "docker")
    monkeypatch.setattr(run, "stage_source", lambda: tmp_path)
    monkeypatch.setattr(run, "_stop_all_host_instances", lambda: None)

    # 1. Timeout enforces exit 124 cleanly in headless mode.
    monkeypatch.setattr(
        run,
        "docker_command",
        lambda **k: [sys.executable, "-c", "import time; time.sleep(5)"],
    )
    code_to = run_sandbox(
        tmp_path,
        command=["claude", "-p", "hi"],
        harnesses=[ClaudeCodeHarness()],
        timeout_s=0.2,
        check_packages=False,
        echo=lambda m: None,
    )
    assert code_to == 124
    assert ".claude/skills/" in (tmp_path / "AGENTS.md").read_text()

    # 2. stream-json lines are teed to build_journal.with_suffix(".jsonl") for telemetry.
    payload = json.dumps({"type": "result", "result": "Sandbox recon OK", "total_cost_usd": 0.37})
    monkeypatch.setattr(
        run,
        "docker_command",
        lambda **k: [sys.executable, "-c", f"print({payload!r})"],
    )
    code_ok = run_sandbox(
        tmp_path,
        command=["claude", "--output-format", "stream-json", "-p", "hi"],
        harnesses=[ClaudeCodeHarness()],
        check_packages=False,
        echo=lambda m: None,
    )
    assert code_ok == 0
    summary, cost, log_path = extract_run_telemetry(tmp_path)
    assert summary == "Sandbox recon OK"
    assert cost == pytest.approx(0.37)
    assert log_path is not None and log_path.suffix == ".jsonl"
