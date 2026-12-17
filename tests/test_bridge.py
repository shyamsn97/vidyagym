"""Bridge protocol, BridgeAdapter, launchers, and the host service, against the fake bridge."""

from __future__ import annotations

import json
import random
import socket
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.gym.env import ContractViolation, VidyaEnv
from vidyagym.package import load_manifest
from vidyagym.package.plugin import BoundGameOperations
from vidyagym.runtime.bridge import BridgeAdapter, check_bridge
from vidyagym.runtime.bridge.codec import from_wire, to_wire
from vidyagym.runtime.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.runtime.launch import (
    LaunchError,
    ProtonLauncher,
    UnsupportedPlatform,
    expand_command,
    select_launcher,
)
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
launch: ["{{python}}", "-m", "vidyagym.runtime.bridge.fake", "--port", "{{port}}"{flag}]
port: {port or free_port()}
ready_timeout_s: 20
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


def test_bridge_reset_diagnostics_before_teardown(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    with FakeBridgeServer() as server:
        report = check_bridge("127.0.0.1", server.port, reset_options={"secret": "private"})
    path = Path(report.measurements["diagnostics"])
    assert path.parent.parent == tmp_path / "diagnostics"
    assert str(path) in next(c.detail for c in report.checks if c.name == "reset")
    data = json.loads(path.read_text())
    assert data["phase"] == "reset" and data["last_completed"] == "hello"
    assert data["frame"] == "unavailable" and data["reset_options"] == {}
    assert "reset needs options.course" in data["error"]


def test_bridge_connect_diagnostic_precedes_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vidyagym.runtime.bridge.client import BridgeClient, BridgeTimeout
    from vidyagym.runtime.bridge.connection import BridgeConnection
    from vidyagym.runtime.launch.run import CLEAN

    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    spec = load_manifest(write_package(tmp_path)).bridge_spec()
    log = tmp_path / "game.log"
    log.write_text("x" * 10000 + "\nAuthorization: private\ngame starting\n")
    stopped = []

    def stop():
        stopped.append(True)
        log.unlink()
        return {"terminal_state": CLEAN}

    def timeout(*args, **kwargs):
        raise BridgeTimeout("timed out")

    monkeypatch.setattr(BridgeClient, "connect", timeout)
    game = SimpleNamespace(log_path=log, alive=lambda: True, stop=stop)
    ops = SimpleNamespace(launch=lambda options: game)
    with pytest.raises(BridgeTimeout, match="timed out.*diagnostics"):
        BridgeConnection.open(spec, ops, attach=False, reset_seed=501,
                              reset_options={"speed": 2, "session_token": "private"})
    assert stopped == [True]
    data = json.loads(next(tmp_path.glob("diagnostics/*/failure.json")).read_text())
    assert data["phase"] == "connect" and data["last_completed"] == "launch"
    assert data["seed"] == 501 and data["reset_options"] == {"speed": 2}
    assert "private" not in data["log_tail"] and "game starting" in data["log_tail"]
    assert len(data["log_tail"]) <= 8192


def test_reset_failure_preserves_cached_frame_and_original_error(tmp_path, monkeypatch):
    from vidyagym.runtime.bridge.client import BridgeError

    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    with FakeBridgeServer() as server:
        adapter = make_env(load_manifest(write_package(tmp_path, port=server.port)), attach=True).adapter
        try:
            adapter.reset(7, COURSE)
            with pytest.raises(BridgeError, match="diagnostics"):
                adapter.reset(8, {"scene": "demo"})
            path = next(tmp_path.glob("diagnostics/*/failure.json"))
            data = json.loads(path.read_text())
            assert data["seed"] == 8 and data["reset_options"] == {"scene": "demo"}
            assert "stale" in data["frame"] and path.with_name("last_frame.png").is_file()
            monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(path))
            with pytest.raises(BridgeError, match="reset needs options.course"):
                adapter.reset(9)
        finally:
            adapter.close()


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
        manifest.bridge_spec(),
        BoundGameOperations(manifest),
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        config=config,
    )
    return VidyaEnv(
        adapter, Cross(), config, capabilities=manifest.descriptor().capabilities
    )


@pytest.mark.slow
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
                manifest.bridge_spec(),
                BoundGameOperations(manifest),
                observation_space=small,
                action_space=ACTION_SPACE,
                config=config,
        )
        env = VidyaEnv(adapter, Cross(), config)
        try:
            observation, _ = env.reset(seed=0)
            *_, info = env.step({"agent_0": MOVE})
            timing = info["timing"]
            assert 0 <= timing["observe_rpc_duration"] <= timing["get_obs_duration"]
            assert 0 <= timing["capture_duration"] <= timing["get_obs_duration"]
        finally:
            env.close()
    assert observation["agent_0"]["pixels"].shape == (8, 12, 3)


def test_stale_seq_is_a_contract_violation(tmp_path):
    with FakeBridgeServer(faults={"stale_seq"}) as server:
        env = make_env(
            load_manifest(write_package(tmp_path, port=server.port)), attach=True
        )
        try:
            env.reset(seed=0)
            with pytest.raises(ContractViolation, match="stale"):
                for _ in range(5):
                    env.step({"agent_0": MOVE})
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
                *_, trunc_map, info = env.step({"agent_0": MOVE})
                truncated = bool(trunc_map["__all__"])
                steps += 1
            assert truncated and steps == 4
            assert info["truncation_reason"] == "adapter_error"
        finally:
            env.close()


@pytest.mark.slow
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


@pytest.mark.slow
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


def test_attach_only_fails_without_a_bridge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIDYAGYM_DEV_DIR", raising=False)
    env = make_env(load_manifest(write_package(tmp_path)), attach=True)
    with pytest.raises(Exception, match="attach=True"):
        env.reset(seed=0)
    env.close()
    data = json.loads(next(tmp_path.glob("notes/dev/diagnostics/*/failure.json")).read_text())
    assert data["phase"] == "connect" and data["seed"] == 0


def test_hung_observe_ends_the_episode_at_the_step_timeout(tmp_path):
    with FakeBridgeServer(faults={"hang_observe"}) as server:
        manifest = load_manifest(
            write_package(tmp_path, port=server.port, extra="step_timeout_s: 0.3\n")
        )
        env = make_env(manifest, attach=True)
        try:
            env.reset(seed=0)
            started = time.monotonic()
            *_, trunc_map, info = env.step({"agent_0": MOVE})
            assert trunc_map["__all__"] and info["truncation_reason"] == "step_timeout"
            assert time.monotonic() - started < 1.5
        finally:
            env.close()


@pytest.mark.slow
def test_bridge_check_leaves_the_game_running_until_install_stops_it(
    tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from vidyagym.cli import app
    from vidyagym.gym.contracts import SimplePlugin
    from vidyagym.runtime.bridge import BridgeClient
    from vidyagym.runtime.launch.game import stop_leftovers

    manifest_path = write_package(tmp_path, exit_on_close=True)
    plugin = SimplePlugin.from_manifest(
        manifest_path,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        tasks={"cross": Cross},
        noop_action={"move": 0, "jump": 0},
    )
    monkeypatch.setattr("vidyagym.gym.registry.get_plugin", lambda adapter_id: plugin)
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


@pytest.mark.parametrize(
    "fault, message",
    [
        (None, None),
        ("drift", "expected +12 ticks, observed +13"),
        ("idle", "while idle: expected +0 ticks, observed +1"),
        ("stale", "stale observation"),
        ("frame", "render counter"),
        ("claim", "capabilities.lockstep"),
    ],
)
def test_installed_bridge_check_lockstep(tmp_path, monkeypatch, fault, message):
    import json

    from typer.testing import CliRunner

    from vidyagym.cli import app
    from vidyagym.gym.contracts import SimplePlugin
    from vidyagym.runtime.bridge import BridgeClient
    from vidyagym.runtime.capture import Frame

    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    package = write_package(tmp_path, timing="{until: lockstep, step_hz: 5, ticks_per_step: 12}")
    plugin = SimplePlugin.from_manifest(
        package, observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        tasks={"cross": Cross}, noop_action={"move": 0, "jump": 0},
    )
    monkeypatch.setattr("vidyagym.gym.registry.get_plugin", lambda adapter_id: plugin)
    monkeypatch.setattr("vidyagym.runtime.bridge.client.listening", lambda *args: True)
    monkeypatch.setattr(BridgeClient, "try_connect", lambda self, timeout: True)
    epoch = tick = 0
    actions = []

    def request(self, msg, timeout=None):
        nonlocal epoch, tick
        state = {"x": 0.0, "airborne": 0}
        if msg["cmd"] == "hello":
            return {
                "protocol": 3, "game": "fake", "game_version": "1", "bridge_version": "1",
                "capabilities": {"lockstep": fault != "claim"},
            }
        if msg["cmd"] == "reset":
            epoch += 1
            tick = 0
            return {"epoch": epoch, "tick": 0, "state": state, "fingerprint": "start",
                    "info": {"sim_t": 0}}
        if msg["cmd"] == "act":
            actions.append(msg["ticks"])
            tick += msg["ticks"] + (fault == "drift")
            return {"seq": msg["seq"]}
        assert msg["cmd"] == "observe"
        reported = tick
        if fault == "idle" and len(actions) == 2:
            tick += 1
        return {
            "epoch": epoch, "seq": len(actions) - 1 - (fault == "stale"), "tick": reported,
            "frames": 1 if fault == "frame" else len(actions), "state": state,
            "info": {"sim_t": tick / 60},
        }

    def capture(self, shape):
        # Identical RGB can be a fresh render of a static scene.
        return Frame(np.zeros((*shape, 3), np.uint8), 0, {}, backend="wsi_shm")

    monkeypatch.setattr(BridgeClient, "request", request)
    monkeypatch.setattr(BridgeAdapter, "capture_window", capture)
    result = CliRunner().invoke(app, ["bridge", "check", "fakejump", "--steps", "2", "--json"])
    data = json.loads(result.stdout)
    if message:
        assert result.exit_code == 1 and not data["ok"]
        assert message in result.stdout
        return
    assert result.exit_code == 0 and data["ok"], data
    assert actions == [12, 12]
    measured = data["measurements"]
    assert measured["ticks_per_step"] == 12 and measured["idle_ticks"] == 0
    assert measured["sim_seconds_per_step"] == pytest.approx(0.2)
    assert measured["observe_p99_ms"] >= 0 and measured["reset_ms"] >= 0
    assert measured["capture_backend"] == "wsi_shm" and measured["rgb"] == "16x16"
    assert measured["actions_applied"] == 2 and measured["rgb_changed_steps"] == 0


@pytest.mark.slow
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
                *_, truncated, info = env.step({"agent_0": jump})
                if ok:
                    assert not truncated["__all__"] and info["action_seq"] == 0
                    assert info["timing"]["time_step_duration"] is None
                    *_, info = env.step({"agent_0": MOVE})
                    assert info["timing"]["time_step_duration"] >= 1 / 15 - 0.005
                else:
                    assert truncated["__all__"] and info["truncation_reason"] == "step_timeout"
            finally:
                env.close()


@pytest.mark.slow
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
    for fault in ("stale_seq", "hang_observe"):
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
    assert select_launcher("windows", "linux").name == "proton"
    assert select_launcher("windows", "windows").name == "native"
    with pytest.raises(UnsupportedPlatform):
        select_launcher("macos", "linux")
    with pytest.raises(UnsupportedPlatform, match="windows.*macos"):
        select_launcher("windows", "macos")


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


def test_protocol_doc_copy_is_current():
    canonical = (ROOT / "vidyagym" / "runtime" / "bridge" / "PROTOCOL.md").read_text()
    assert "hello" in canonical
    assert "vidyagym/runtime/bridge/PROTOCOL.md" in (
        ROOT / "docs" / "BRIDGE_PROTOCOL.md"
    ).read_text()
