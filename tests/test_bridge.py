"""Bridge protocol, BridgeAdapter, launchers, and the host service, against the fake bridge."""

from __future__ import annotations

import random
import socket
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.bridge import BridgeAdapter, check_bridge
from vidyagym.bridge.codec import from_wire, to_wire
from vidyagym.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.host import HostServer, RemoteHost, auto_approve
from vidyagym.launch import (
    CrossOverLauncher,
    LaunchError,
    ProtonLauncher,
    UnsupportedPlatform,
    expand_command,
    select_launcher,
)
from vidyagym.package import Platform, load_manifest
from vidyagym.runtime import ContractViolation, VidyaEnv
from vidyagym.schemas import AdapterConfig, TaskResult

ROOT = Path(__file__).resolve().parents[1]
MOVE = {"move": 1, "jump": 0}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def write_package(
    directory: Path,
    adapter_id: str = "fakejump",
    port: int | None = None,
    extra: str = "",
    exit_on_close: bool = False,
    timing: str = "{step_hz: 15}",
) -> Path:
    """A package for the fake game; 15 Hz keeps the 60 fps fake within `min_fps`."""

    directory.mkdir(parents=True, exist_ok=True)
    flag = ', "--exit-on-close"' if exit_on_close else ""
    (directory / "vidyagym.yaml").write_text(
        f"""\
id: {adapter_id}
display_name: Fake Jump
platform: any
launch: ["{{python}}", "-m", "vidyagym.bridge.fake", "--port", "{{port}}"{flag}]
port: {port or free_port()}
ready_timeout_s: 20
pixels: bridge
timing: {timing}
{extra}tasks:
  cross: reach the end of the course
""",
        encoding="utf-8",
    )
    return directory


def jump_course(seed: int | None, length: int = 12, gaps: int = 3) -> dict:
    """The fake game's course, owned by the task side: single-cell gaps, never adjacent."""

    rng = random.Random(seed or 0)
    while True:
        cells = sorted(rng.sample(range(2, length - 1), gaps))
        if all(b - a > 1 for a, b in zip(cells, cells[1:])):
            return {"length": length, "gaps": cells}


COURSE = {"course": jump_course(0)}


class Cross:
    id = "cross"
    max_steps = 30

    def reset_options(self, seed):
        return COURSE

    def begin(self, initial):
        pass

    def describe(self, state):
        return f"x={float(state['x']):g}"

    def evaluate(self, transition):
        done = any(event.kind == "goal_reached" for event in transition.events)
        return TaskResult(
            {"goal": 1.0 if done else 0.0}, terminated=done, reason="goal"
        )


def make_env(manifest, **options) -> VidyaEnv:
    config = AdapterConfig(
        game=manifest.id, task="cross", options=options, timing=manifest.timing
    )
    adapter = BridgeAdapter(
        manifest,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        config=config,
    )
    return VidyaEnv(
        adapter, Cross(), config, capabilities=manifest.descriptor().capabilities
    )


def test_bridge_adapter_attaches_and_returns_pixels_and_state(tmp_path):
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        env = make_env(manifest, attach=True)
        try:
            observation, info = env.reset(seed=0)
            assert observation["pixels"].shape == (16, 16, 3)
            assert observation["pixels"].dtype == np.uint8
            assert float(observation["state"]["x"]) == 0.0
            assert info["fingerprint"]
            assert env.capabilities.ready and env.capabilities.frame_times
            terminated, steps, xs = False, 0, []
            while not terminated and steps < 60:
                observation, reward, terminated, truncated, info = env.step(MOVE)
                xs.append(float(observation["state"]["x"]))
                steps += 1
            assert terminated and reward == 1.0
            assert info["terminal_reason"] == "goal"
            assert xs == sorted(xs) and xs[-1] == 12.0
            goal = next(e for e in info["events"] if e["kind"] == "goal_reached")
            assert 0 < goal["t"] <= info["t"] + 0.005
            assert info["timing"]["frame_interval"] == pytest.approx(1 / 60, rel=0.3)
        finally:
            env.close()


def test_bridge_renders_at_the_plugin_frame_size(tmp_path):
    small = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, (8, 12, 3), np.uint8),
            "state": OBSERVATION_SPACE["state"],
        }
    )
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        config = AdapterConfig(game=manifest.id, task="cross", options={"attach": True})
        adapter = BridgeAdapter(
            manifest, observation_space=small, action_space=ACTION_SPACE, config=config
        )
        env = VidyaEnv(adapter, Cross(), config)
        try:
            observation, _ = env.reset(seed=0)
        finally:
            env.close()
    assert observation["pixels"].shape == (8, 12, 3)


def test_stale_seq_is_a_contract_violation(tmp_path):
    with FakeBridgeServer(faults={"stale_seq"}) as server:
        env = make_env(
            load_manifest(write_package(tmp_path, port=server.port)), attach=True
        )
        try:
            env.reset(seed=0)
            with pytest.raises(ContractViolation, match="stale"):
                for _ in range(5):
                    env.step(MOVE)
        finally:
            env.close()


def test_bridge_crash_becomes_truncation(tmp_path):
    with FakeBridgeServer(crash_after=2) as server:
        env = make_env(
            load_manifest(write_package(tmp_path, port=server.port)), attach=True
        )
        try:
            env.reset(seed=0)
            truncated, steps = False, 0
            while not truncated and steps < 6:
                *_, truncated, info = env.step(MOVE)
                steps += 1
            assert truncated and steps == 4
            assert info["truncation_reason"] == "adapter_error"
        finally:
            env.close()


def test_bridge_adapter_launches_and_stops_the_game(tmp_path):
    manifest = load_manifest(write_package(tmp_path))
    env = make_env(manifest, attach=False)
    try:
        env.reset(seed=0)
        env.step(MOVE)
        game = env.adapter.game
        assert game is not None and game.alive()
    finally:
        env.close()
    deadline = time.time() + 5
    while game.alive() and time.time() < deadline:
        time.sleep(0.05)
    assert not game.alive()


def test_detached_game_outlives_the_env_for_the_next_attach(tmp_path):
    manifest = load_manifest(write_package(tmp_path))
    first = make_env(manifest, attach=False)
    try:
        first.reset(seed=0)
        game = first.adapter.detach()
    finally:
        first.close()
    try:
        assert game is not None and game.alive()
        second = make_env(manifest, attach=True)
        try:
            second.reset(seed=0)
            assert second.adapter.game is None
        finally:
            second.close()
        assert game.alive()
    finally:
        game.stop()
    assert not game.alive()


def test_attach_only_fails_without_a_bridge(tmp_path):
    env = make_env(load_manifest(write_package(tmp_path)), attach=True)
    with pytest.raises(Exception, match="attach=True"):
        env.reset(seed=0)
    env.close()


def test_hung_observe_ends_the_episode_at_the_step_timeout(tmp_path):
    with FakeBridgeServer(faults={"hang_observe"}) as server:
        manifest = load_manifest(
            write_package(tmp_path, port=server.port, extra="step_timeout_s: 0.3\n")
        )
        env = make_env(manifest, attach=True)
        try:
            env.reset(seed=0)
            started = time.monotonic()
            *_, truncated, info = env.step(MOVE)
            assert truncated and info["truncation_reason"] == "step_timeout"
            assert time.monotonic() - started < 1.5
        finally:
            env.close()


def test_bridge_check_leaves_the_game_running_until_install_stops_it(
    tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from vidyagym.bridge import BridgeClient
    from vidyagym.cli import app
    from vidyagym.launch.game import stop_leftovers
    from vidyagym.runtime import SimplePlugin

    manifest_path = write_package(tmp_path, exit_on_close=True)
    plugin = SimplePlugin.from_manifest(
        manifest_path,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        tasks={"cross": Cross},
        noop_action={"move": 0, "jump": 0},
    )
    monkeypatch.setattr("vidyagym.registry.get_plugin", lambda adapter_id: plugin)
    result = CliRunner().invoke(app, ["bridge", "check", "fakejump"])
    client = BridgeClient("127.0.0.1", load_manifest(manifest_path).port)
    try:
        assert result.exit_code == 0, result.output
        assert "launching fakejump" in result.stderr and "BRIDGE OK" in result.stdout
        assert client.try_connect()
        client.close()
        assert len(stop_leftovers("fakejump")) == 1
        assert not client.try_connect(timeout=0.5)
        assert stop_leftovers("fakejump") == []
    finally:
        if client.try_connect(timeout=0.2):
            client.request({"cmd": "close"})
            client.close()


def test_until_ready_waits_for_the_game(tmp_path):
    for faults, ok in ((set(), True), ({"not_ready"}, False)):
        with FakeBridgeServer(faults=faults) as server:
            report = check_bridge(
                "127.0.0.1",
                server.port,
                action_space=ACTION_SPACE,
                observation_space=OBSERVATION_SPACE,
                action=MOVE,
                steps=5,
                reset_options=COURSE,
                until="ready",
            )
            assert report.passed is ok, report.model_dump()
            manifest = load_manifest(
                write_package(
                    tmp_path / str(ok),
                    port=server.port,
                    timing="{step_hz: 15, until: ready}",
                    extra="step_timeout_s: 0.5\n",
                )
            )
            env = make_env(manifest, attach=True)
            try:
                env.reset(seed=0)
                jump = {"move": 1, "jump": 1}
                *_, truncated, info = env.step(jump)
                if ok:
                    assert not truncated and info["action_seq"] == 0
                    assert info["timing"]["time_step_duration"] is None
                    *_, info = env.step(MOVE)
                    assert info["timing"]["time_step_duration"] >= 1 / 15 - 0.005
                else:
                    assert truncated and info["truncation_reason"] == "step_timeout"
            finally:
                env.close()


def test_bridge_check_passes_clean_and_catches_faults():
    with FakeBridgeServer() as server:
        report = check_bridge(
            "127.0.0.1",
            server.port,
            action_space=ACTION_SPACE,
            observation_space=OBSERVATION_SPACE,
            action=MOVE,
            steps=5,
            reset_options=COURSE,
        )
        assert report.passed, report.model_dump()
    for fault in ("stale_seq", "no_pixels", "hang_observe"):
        with FakeBridgeServer(faults={fault}) as server:
            report = check_bridge(
                "127.0.0.1",
                server.port,
                action_space=ACTION_SPACE,
                observation_space=OBSERVATION_SPACE,
                action=MOVE,
                steps=5,
                reset_options=COURSE,
            )
            assert not report.passed, fault


def test_codec_round_trips_nested_spaces():
    action = ACTION_SPACE.sample()
    assert from_wire(to_wire(action), ACTION_SPACE) == {
        k: int(v) for k, v in action.items()
    }
    state = from_wire({"x": 3.0, "airborne": 1}, OBSERVATION_SPACE["state"])
    assert state in OBSERVATION_SPACE["state"]


def test_launcher_matrix():
    assert select_launcher("any", "macos").name == "native"
    assert select_launcher("windows", "macos").name == "crossover"
    assert select_launcher("windows", "linux").name == "proton"
    assert select_launcher("windows", "windows").name == "native"
    with pytest.raises(UnsupportedPlatform):
        select_launcher("macos", "linux")
    assert select_launcher("windows", "macos", override="native").name == "native"


def test_crossover_wraps_and_translates_paths(tmp_path):
    launcher = CrossOverLauncher(
        app=tmp_path / "CrossOver.app", bottle="Games", bottles_dir=tmp_path
    )
    assert launcher.wrap(["C:\\Game\\game.exe"])[1:] == [
        "--bottle",
        "Games",
        "C:\\Game\\game.exe",
    ]
    assert (
        launcher.to_host_path("C:\\Games\\X\\x.exe")
        == tmp_path / "Games/drive_c/Games/X/x.exe"
    )
    assert not launcher.available()[0]


def test_proton_wraps_with_umu(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTONPATH", raising=False)
    launcher = ProtonLauncher(umu="umu-run", prefixes=tmp_path)
    assert launcher.wrap(["game.exe"]) == ["umu-run", "game.exe"]
    env = launcher.environment("demo")
    assert env["WINEPREFIX"] == str(tmp_path / "demo")
    assert "GAMEID" in env


def test_expand_command_placeholders(tmp_path):
    command = expand_command(
        ["{python}", "{game_dir}/x", "--port={port}", '{"a": 1}'],
        game_dir=tmp_path,
        port=9,
    )
    assert command == [sys.executable, f"{tmp_path}/x", "--port=9", '{"a": 1}']
    with pytest.raises(LaunchError):
        expand_command(["{game_dir}"], game_dir=None, port=1)


def test_platform_enum_values():
    assert {p.value for p in Platform} == {"any", "windows", "macos", "linux"}


def test_host_service_auth_scope_and_launch(tmp_path):
    workspace = tmp_path / "ws"
    write_package(workspace / "vidyagym-fakejump")
    server = HostServer(workspace, approve=auto_approve, log=lambda message: None).start()
    try:
        with pytest.raises(LaunchError, match="401"):
            RemoteHost(server.url, "wrong").call("GET", "/packages")
        client = RemoteHost(server.url, server.token)
        assert client.call("GET", "/packages")["packages"] == {
            "fakejump": "vidyagym-fakejump"
        }
        with pytest.raises(LaunchError, match="404"):
            client.call("POST", "/launch", {"package": "notdeclared"})
        with pytest.raises(LaunchError):
            client.call("GET", "/ls/fakejump?path=../..")

        launched = client.call("POST", "/launch", {"package": "fakejump"})
        port = launched["port"]
        report = check_bridge(
            "127.0.0.1",
            port,
            action=MOVE,
            steps=3,
            observation_space=OBSERVATION_SPACE,
            reset_options=COURSE,
            wait=10,
        )
        assert report.passed, report.model_dump()
        assert client.call("GET", f"/instances/{launched['instance']}")["alive"]
        client.call("POST", "/stop", {"instance": launched["instance"]})
        assert not client.call("GET", f"/instances/{launched['instance']}")["alive"]
    finally:
        server.stop()


def test_protocol_doc_copy_is_current():
    canonical = (ROOT / "vidyagym" / "bridge" / "PROTOCOL.md").read_text()
    assert (ROOT / "docs" / "BRIDGE_PROTOCOL.md").read_text() == canonical
