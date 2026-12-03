"""Agent helpers: categorical actions, policies, trace tools, bridge send, and the fixes they
came with (docs/AGENT_HELPERS.md)."""

from __future__ import annotations

from typing import Any

import importlib
import json
import string
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from typer.testing import CliRunner

from tests.test_validity import counter_env, win
from vidyagym.cli import app
from vidyagym.gym.actions import (
    ActionConfig,
    ActionConfigError,
    ActionMap,
    DiscreteActions,
    resolve_actions,
)
from vidyagym.gym.adapters.plugin import CAPABILITIES, TIMING, CounterTask, DummyAdapter
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.policies import legal_actions, legal_policy, load_policy
from vidyagym.gym.policies.jev import jev
from vidyagym.gym.rollout import Rollout
from vidyagym.gym.traces import (
    frames_path,
    read_trace,
    replay,
    restart_episodes,
)
from vidyagym.gym.traces.verify import verify_trace
from vidyagym.gym.wrappers import Record
from vidyagym.package.docs import space_text
from vidyagym.runtime.bridge.fake import FakeBridgeServer
from vidyagym.schemas import AdapterConfig

tracetools = importlib.import_module("vidyagym.gym.traces.render")

runner = CliRunner()

LOOK = gym.spaces.Dict(
    {
        "forward": gym.spaces.Discrete(2),
        "yaw": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32),
        "pitch": gym.spaces.Box(-5.0, 5.0, shape=(), dtype=np.float32),
    }
)


# --------------------------------------------------------------------------- actions


def test_axes_become_discrete_with_an_exact_zero():
    actions = ActionMap(LOOK)
    assert actions.space["forward"] == gym.spaces.Discrete(2)
    assert actions.space["yaw"] == gym.spaces.Discrete(11)
    yaw = actions.tables["yaw"]
    assert yaw[0] == -10 and yaw[-1] == 10 and 0.0 in yaw
    assert np.all(np.diff(yaw) > 0)
    steps = np.diff(yaw)
    assert steps[5] < steps[0], "mu-law bins are finer near zero"
    table = ActionConfig.from_dict({"bins": 4, "spacing": "uniform"}).table("yaw", LOOK["yaw"])
    assert len(table) == 4 and 0.0 in table


def test_decode_and_encode_round_trip():
    actions = ActionMap(LOOK)
    zero = int(np.flatnonzero(actions.tables["yaw"] == 0.0)[0])
    decoded = actions.decode({"forward": 1, "yaw": 0, "pitch": 10})
    assert decoded["forward"] == 1
    assert decoded["yaw"].dtype == np.float32 and float(decoded["yaw"]) == -10.0
    assert float(decoded["pitch"]) == 5.0
    assert actions.encode({"forward": 0, "yaw": 0.0, "pitch": 0.1})["yaw"] == zero
    assert LOOK.contains(decoded)


def test_axis_overrides_and_precedence():
    declared = {"bins": 7, "axes": {"yaw": {"bins": 15}}}
    config = resolve_actions(declared, {"axes": {"yaw": {"spacing": "uniform"}}})
    assert config.bins == 7
    assert config.axes["yaw"].bins == 15 and config.axes["yaw"].spacing == "uniform"
    explicit = resolve_actions(declared, {"axes": {"pitch": {"values": [-1, 0, 1]}}})
    assert list(ActionMap(LOOK, explicit).tables["pitch"]) == [-1, 0, 1]
    assert resolve_actions(declared, False).discretize is False
    assert ActionMap(LOOK, resolve_actions(declared, False)).space is LOOK


def test_bad_action_configs_are_rejected():
    for data, match in (
        ({"bins": 1}, "bins"),
        ({"spacing": "log"}, "spacing"),
        ({"axes": {"yaw": {"low": 3, "high": 1}}}, "low"),
        ({"colour": 1}, "unknown"),
    ):
        with pytest.raises(ActionConfigError, match=match):
            ActionConfig.from_dict(data)
    with pytest.raises(ActionConfigError, match="scalar"):
        ActionMap(gym.spaces.Dict({"look": gym.spaces.Box(-1, 1, (2,))}))
    with pytest.raises(ActionConfigError, match="unbounded"):
        ActionMap(gym.spaces.Dict({"yaw": gym.spaces.Box(-np.inf, np.inf, ())}))


def test_wrapper_works_on_any_gymnasium_env():
    class Look(gym.Env):
        action_space = LOOK
        observation_space = gym.spaces.Discrete(1)

        def reset(self, *, seed=None, options=None):
            return 0, {}

        def step(self, action):
            self.last = action
            return 0, 0.0, False, False, {}

    env = DiscreteActions(Look(), {"bins": 5})
    assert env.action_space["yaw"] == gym.spaces.Discrete(5)
    env.reset()
    env.step({"forward": 1, "yaw": 4, "pitch": 2})
    assert float(env.unwrapped.last["yaw"]) == 10.0 and float(env.unwrapped.last["pitch"]) == 0.0
    assert env.get_wrapper_attr("encode")({"forward": 0, "yaw": 10.0, "pitch": 0.0})["yaw"] == 4


class Looker(DummyAdapter):
    """The counter game steered by a yaw axis: positive yaw adds one, negative subtracts one."""

    action_space = LOOK
    noop_action = {"forward": 0, "yaw": np.float32(0.0), "pitch": np.float32(0.0)}
    probe_action = None

    def __init__(self, config):
        super().__init__(config)
        self.sent = []

    def act(self, action):
        self.sent.append(action)
        yaw = float(action["yaw"])
        return super().act(1 if yaw > 0 else 2 if yaw < 0 else 0)


def test_env_exposes_bins_sends_values_and_records_the_tables():
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    adapter = Looker(config)
    env = VidyaEnv(adapter, CounterTask(), config, capabilities=CAPABILITIES)
    env = DiscreteActions(env)
    env = trace = Record(env, environment="dummy/counter")
    rollout = Rollout(env)
    try:
        assert env.action_space["yaw"] == gym.spaces.Discrete(11)
        noop = env.noop_action
        assert env.action_space.contains(noop)
        assert env.action_map.decode(noop)["yaw"] == 0.0
        rollout.reset(0)
        rollout.step({**noop, "yaw": 10})
        rollout.step(noop)
        assert any(float(sent["yaw"]) == 10.0 for sent in adapter.sent)
        assert all(LOOK.contains(sent) for sent in adapter.sent)
    finally:
        env.close()
    head = trace.lines[0]
    assert head["actions"]["bins"] == 11
    assert len(head["actions"]["tables"]["yaw"]) == 11
    assert isinstance(trace.lines[-1]["action"]["yaw"], int)


# --------------------------------------------------------------------------- traces


class Crashes(DummyAdapter):
    def __init__(self, config, crash_at=2):
        super().__init__(config)
        self.crash_at = crash_at

    def act(self, action):
        if self.action_seq + 1 >= self.crash_at:
            raise RuntimeError("bridge went away")
        return super().act(action)


def crashed_trace():
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    env = VidyaEnv(Crashes(config), CounterTask(), config, capabilities=CAPABILITIES)
    env = trace = Record(env, environment="dummy/counter", frames=True)
    rollout = Rollout(env)
    try:
        rollout.run(lambda: 1, seed=0, cap=10)
    finally:
        env.close()
    return trace.lines


def test_trace_keeps_the_error_and_replay_skips_it():
    lines = crashed_trace()
    failed = [line for line in lines if line.get("reason") == "adapter_error"]
    assert failed and "bridge went away" in failed[0]["error"]
    results = replay(CounterTask(), lines, DummyAdapter.observation_space)
    steps = [line for line in lines if line["type"] == "step"]
    assert len(results) == len(steps) - len(failed)
    report = verify_trace(lines)
    assert {c.name: c.status.value for c in report.checks}["replay"] == "passed"
    assert tracetools.error_steps(lines) and "bridge went away" in tracetools.error_steps(lines)[0]


def test_restarts_are_found_from_the_connection_count():
    lines = [
        {"type": "header"},
        {"type": "reset", "connection": 1},
        {"type": "reset", "connection": 1},
        {"type": "reset", "connection": 2},
        {"type": "reset", "connection": None},
    ]
    assert restart_episodes(lines) == [2]


def test_trace_show_summary_stats_and_step():
    lines = win(CounterTask(), waits=1)["trace"]
    summary = tracetools.summary(lines)
    assert summary[0].startswith("dummy/counter")
    assert "terminated task_success" in summary[-1]
    stats = tracetools.stats(lines, "action")
    assert stats[0].split()[:2] == ["value", "steps"]
    assert {row.split()[0] for row in stats[1:]} == {"0", "1"}
    assert tracetools.step_line(lines, 0, 0)["type"] == "reset"
    assert tracetools.step_line(lines, 0, 1)["action"] == 0
    with pytest.raises(IndexError):
        tracetools.step_line(lines, 1, 0)
    assert tracetools.lookup({"a": {"b": [1, 2]}}, "a.b.-1") == 2


def test_trace_record_pixels_and_render(tmp_path):
    out = tmp_path / "t.jsonl"
    done = runner.invoke(
        app,
        ["trace", "record", "dummy/counter", "--out", str(out), "--steps", "5", "--pixels"],
    )
    assert done.exit_code == 0, done.output
    assert frames_path(out).is_file()
    lines = read_trace(out)
    assert all(line.get("frame") for line in lines[1:])
    shown = runner.invoke(app, ["trace", "show", str(out), "--errors", "--stats"])
    assert shown.exit_code == 0 and "0 failed steps" in shown.output
    sheet = runner.invoke(app, ["trace", "render", str(out), "--out", str(tmp_path / "s.png")])
    assert sheet.exit_code == 0, sheet.output
    assert (tmp_path / "s.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "0:0" in sheet.output
    animated = runner.invoke(
        app, ["trace", "render", str(out), "--out", str(tmp_path / "a.apng"), "--fps", "5"]
    )
    assert animated.exit_code == 0, animated.output
    data = (tmp_path / "a.apng").read_bytes()
    assert b"acTL" in data and b"fdAT" in data
    missing = runner.invoke(
        app, ["trace", "render", str(tmp_path / "none.jsonl"), "--out", "x.png"]
    )
    assert missing.exit_code != 0
    trace = tmp_path / "unframed.jsonl"
    trace.write_text(json.dumps({"type": "header"}) + "\n")
    with pytest.raises(tracetools.RenderError, match="--pixels"):
        tracetools.render(trace, tmp_path / "x.png")


def test_contact_sheet_lays_frames_out_in_a_grid():
    frames = [np.full((4, 6, 3), n * 40, np.uint8) for n in range(5)]
    sheet = tracetools.contact_sheet(frames, columns=3, gap=1)
    assert sheet.shape == (2 * 5 + 1, 3 * 7 + 1, 3)
    assert sheet[1, 1, 0] == 0 and sheet[1, 8, 0] == 40 and sheet[6, 1, 0] == 120


# --------------------------------------------------------------------------- policies


class Moves(CounterTask):
    def legal_actions(self, observation):
        counter = int(observation["state"]["counter"][0])
        moves = {"up": (1, "add one"), "wait": (0, "wait")}
        if counter > 0:
            moves["down"] = (2, "subtract one")
        return moves


def test_legal_policy_samples_only_legal_moves():
    env = counter_env(Moves())
    try:
        observation, _ = env.reset(seed=0)
        act = legal_policy(env, seed=1)
        assert {act(observation) for _ in range(30)} == {0, 1}
        assert set(legal_actions(env, observation)) == {"up", "wait"}
    finally:
        env.close()


def test_load_policy_from_a_file(tmp_path):
    (tmp_path / "pol.py").write_text("def factory(env):\n    return lambda observation: 1\n")
    env = counter_env(CounterTask())
    try:
        assert load_policy(f"{tmp_path / 'pol.py'}:factory", env)(None) == 1
        with pytest.raises(ValueError, match="expected"):
            load_policy("nonsense", env)
    finally:
        env.close()


class FakeJev:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def system_one(self, *, state, questions, **kwargs):
        self.calls.append((state, {k: q.criteria for k, q in questions.items()}, kwargs))
        return SimpleNamespace(
            choices={k: SimpleNamespace(choice=self.answer) for k in questions}
        )


def test_jev_picks_from_the_legal_moves():
    env = counter_env(Moves())
    try:
        observation, _ = env.reset(seed=0)
        client = FakeJev("up")
        act = jev(env, client=client, include_screen=False)
        assert act(observation) == 1
        assert act(observation) == 1
        state, criteria, _ = client.calls[0]
        assert "counter is 0" in state and criteria["action"] == {"up": "add one", "wait": "wait"}
        with pytest.raises(RuntimeError, match="not a legal move"):
            jev(env, client=FakeJev("down"), include_screen=False)(observation)
    finally:
        env.close()
    plain = counter_env(CounterTask())
    try:
        obs, _ = plain.reset(seed=0)
        assert jev(plain, client=FakeJev("1"), include_screen=False)(obs) == 1
    finally:
        plain.close()


def test_play_with_a_policy_records_each_attempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "up.py").write_text("def factory(env):\n    return lambda observation: 1\n")
    record = tmp_path / "runs" / "dummy-counter-seed0.json"
    done = runner.invoke(
        app,
        [
            "play",
            "dummy/counter",
            "--policy",
            f"{tmp_path / 'up.py'}:factory",
            "--episodes",
            "2",
            "--record",
            str(record),
        ],
    )
    assert done.exit_code == 0, done.output
    assert done.output.count("success=True") == 2
    saved = sorted((tmp_path / "runs").glob("*.json"))
    assert len(saved) == 2
    assert frames_path(saved[0]).is_file()
    data = json.loads(saved[0].read_text())
    assert data["success"] is True and data["trace"][0]["type"] == "header"
    both = runner.invoke(app, ["play", "dummy/counter"])
    assert both.exit_code != 0


# --------------------------------------------------------------------------- other fixes


def test_text_spaces_are_described_without_control_characters():
    text = space_text(gym.spaces.Text(max_length=64, charset=string.printable))
    assert "\r" not in text and "\n" not in text and "\x0b" not in text
    assert "letters" in text and "digits" in text


def test_multi_file_install_places_every_file(tmp_path):
    from vidyagym.package.install import place
    from vidyagym.package.manifest import load_manifest
    from vidyagym.package.scaffold import scaffold

    root = tmp_path / "vidyagym-multi"
    scaffold("multi", root)
    (root / "bridge" / "a.dll").write_text("a")
    (root / "bridge" / "a.json").write_text("{}")
    manifest = root / "vidyagym.yaml"
    manifest.write_text(
        manifest.read_text().replace(
            "# install: {}",
            "install:\n  - {from: bridge/a.dll, to: mods/a/}\n  - {from: bridge/a.json, to: mods/a/}",
        )
    )
    game = tmp_path / "game"
    game.mkdir()
    place(load_manifest(root), game)
    assert (game / "mods" / "a" / "a.dll").is_file() and (game / "mods" / "a" / "a.json").is_file()


def test_qualify_show_prints_a_saved_report(tmp_path):
    report = {
        "ok": False,
        "adapter_id": "dummy",
        "task": "counter",
        "checks": [
            {"name": "reset", "status": "passed"},
            {"name": "agent_runs", "status": "failed", "detail": "no recorded agent runs"},
        ],
    }
    path = tmp_path / "q.json"
    path.write_text(json.dumps(report))
    shown = runner.invoke(app, ["qualify", "--show", str(path)])
    assert shown.exit_code == 1
    assert "no recorded agent runs" in shown.output and "FAILED" in shown.output
    assert runner.invoke(app, ["qualify"]).exit_code != 0


# --------------------------------------------------------------------------- bridge send


def test_bridge_send_and_watch(tmp_path, monkeypatch):
    from tests.test_bridge import write_package
    from vidyagym.package import load_manifest

    with FakeBridgeServer() as server:
        port = str(server.port)
        hello = runner.invoke(app, ["bridge", "send", '{"cmd": "hello", "protocol": 3}', "--port", port])
        assert hello.exit_code == 0, hello.output
        assert json.loads(hello.output)["game"] == "fake-jump"
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        monkeypatch.setattr("vidyagym.runtime.bridge.tools.package_manifest", lambda adapter: manifest)
        monkeypatch.setattr(
            "vidyagym.runtime.bridge.tools.package_manifest",
            lambda adapter: manifest,
        )
        frame = tmp_path / "f.png"
        observed = runner.invoke(app, ["bridge", "send", "fakejump", "--frame", str(frame)])
        assert observed.exit_code == 0, observed.output
        assert '"state"' in observed.output and frame.is_file()
    with FakeBridgeServer() as server:
        watched = runner.invoke(
            app,
            ["bridge", "send", "--port", str(server.port), "--watch", "0.3", "--interval", "0.1"],
        )
        assert watched.exit_code == 0, watched.output
        assert watched.output.count("tick=") >= 2
    refused = runner.invoke(app, ["bridge", "send", "--port", "1"])
    assert refused.exit_code == 1 and "nothing accepts connections" in refused.output


def test_watch_flags_a_window_that_stops_following_the_game():
    from vidyagym.runtime.bridge.tools import watch

    frame = np.zeros((2, 2, 3), np.uint8)

    def rows(replies, seconds=10.0):
        client = SimpleNamespace(request=lambda message: next(replies))
        found = []
        for row in watch(client, seconds, 0.0, capture=lambda: frame, sleep=lambda s: None):
            found.append(row)
            if len(found) == 4:
                break
        return found

    replies = iter([{"frames": n} for n in range(1, 10)])
    assert len(rows(replies, seconds=0.0)) == 1
    assert [row["frozen"] for row in rows(replies)] == [False, False, True, True]
    assert not any(row["frozen"] for row in rows(iter([{"frames": 5}] * 4)))


def test_um_passthrough_reaches_the_knowledge_base():
    done = runner.invoke(app, ["um", "kb", "search", "no-such-game-xyz"])
    assert done.exit_code == 0, done.output


def test_systemone_policy_sends_scaled_screen_and_discrete_bin_labels():
    import io

    from PIL import Image as PILImage

    from vidyagym.gym.actions import ActionConfig, DiscreteActions
    from vidyagym.gym.policies.systemone import ImagePayload, SystemOnePolicy

    class FakeEnv(gym.Env):
        observation_space = gym.spaces.Dict(
            {
                "pixels": gym.spaces.Box(0, 255, shape=(90, 160, 3), dtype=np.uint8),
                "text": gym.spaces.Text(max_length=256),
            }
        )
        action_space = gym.spaces.Dict(
            {
                "forward": gym.spaces.Discrete(2),
                "yaw": gym.spaces.Box(-45.0, 45.0, shape=(1,), dtype=np.float32),
            }
        )

    env = DiscreteActions(FakeEnv(), ActionConfig(bins=5))
    seen: list[tuple[Any, dict[str, Any]]] = []

    class FakeBackend:
        def answer(self, state, questions):
            seen.append((state, dict(questions)))
            return {"forward": "1", "yaw": "2"}

    policy = SystemOnePolicy(env, FakeBackend())
    obs = {
        "pixels": np.full((90, 160, 3), 120, dtype=np.uint8),
        "text": "On platform 2 of 6.",
    }
    action = policy(obs)
    assert action == {"forward": 1, "yaw": 2}
    state, questions = seen[0]
    assert state["text"] == "On platform 2 of 6."
    assert isinstance(state["screen"], ImagePayload)
    img = PILImage.open(io.BytesIO(state["screen"].data))
    assert min(img.size) >= 280 and max(img.size) <= 1568
    assert questions["forward"].criteria == {"0": "release", "1": "hold"}
    assert questions["yaw"].criteria["2"] == "no turn"
    assert "left" in questions["yaw"].criteria["0"]
    assert "right" in questions["yaw"].criteria["4"]


def test_systemone_policy_uses_legal_actions_when_present():
    from vidyagym.gym.policies.systemone import SystemOnePolicy

    class TaskWithMoves:
        def legal_actions(self, obs):
            return {"hit": (1, "Strike the enemy"), "pass": (0, "End turn")}

    class FakeEnv(gym.Env):
        observation_space = gym.spaces.Dict({"text": gym.spaces.Text(max_length=128)})
        action_space = gym.spaces.Discrete(2)
        task = TaskWithMoves()

    seen: list[dict[str, Any]] = []

    class FakeBackend:
        def answer(self, state, questions):
            seen.append(dict(questions))
            return {"action": "hit"}

    policy = SystemOnePolicy(FakeEnv(), FakeBackend())
    assert policy({"text": "Your turn."}) == 1
    assert set(seen[0]) == {"action"}
    assert seen[0]["action"].criteria == {"hit": "Strike the enemy", "pass": "End turn"}


def test_systemone_policy_only_queries_active_controls_and_masks():
    from vidyagym.gym.policies.systemone import SystemOnePolicy

    class ActiveEnv(gym.Env):
        observation_space = gym.spaces.Dict({"text": gym.spaces.Text(max_length=128)})
        action_space = gym.spaces.Dict(
            {
                "w": gym.spaces.Discrete(2),
                "mouse_left": gym.spaces.Discrete(2),
                "yaw": gym.spaces.Discrete(5),
                "pitch": gym.spaces.Discrete(5),
            }
        )
        active_controls = ("mouse_left", "yaw")
        noop_action = {"w": 0, "mouse_left": 0, "yaw": 2, "pitch": 2}

    seen: list[dict[str, Any]] = []

    class FakeBackend:
        def answer(self, state, questions):
            seen.append(dict(questions))
            return {"mouse_left": "1", "yaw": "3"}

    policy = SystemOnePolicy(ActiveEnv(), FakeBackend())
    act = policy({"text": "Aim"})
    assert set(seen[0]) == {"mouse_left", "yaw"}
    assert act == {"w": 0, "mouse_left": 1, "yaw": 3, "pitch": 2}

    # Action mask takes precedence and fixes single-choice keys without querying them
    masked_env = ActiveEnv()
    masked_env.action_mask = {
        "w": np.array([True, False]),
        "mouse_left": np.array([True, True]),
        "yaw": np.array([False, True, True, True, False]),
        "pitch": np.array([False, False, True, False, False]),
    }
    seen.clear()
    policy2 = SystemOnePolicy(masked_env, FakeBackend())
    act2 = policy2({"text": "Aim"})
    assert set(seen[0]) == {"mouse_left", "yaw"}
    assert set(seen[0]["yaw"].criteria) == {"1", "2", "3"}
    assert act2 == {"w": 0, "mouse_left": 1, "yaw": 3, "pitch": 2}


def test_build_budget_flags_and_timeout_parser(tmp_path):
    from vidyagym.builder.workspace import WorkspaceBuilder, parse_timeout

    assert parse_timeout("30m") == 1800.0
    assert parse_timeout("1.5h") == 5400.0
    assert parse_timeout("45s") == 45.0
    assert parse_timeout("120") == 120.0
    with pytest.raises(ValueError):
        parse_timeout("0m")

    builder = WorkspaceBuilder(tmp_path)
    cmd = builder.command("claude", prompt="build it", interactive=False, max_budget_usd=5.0)
    assert "--max-budget-usd" in cmd and "5.0" in cmd


def test_build_timeout_stops_running_instances(tmp_path, monkeypatch):
    import subprocess
    import vidyagym.builder.workspace as ws_mod
    import vidyagym.runtime.host as host_mod
    from vidyagym.builder.workspace import WorkspaceBuilder

    stopped: list[str] = []

    class FakeHost:
        def instances(self):
            return {
                "instances": [
                    {"instance": "balatro-7795", "package": "balatro", "alive": True},
                    {"instance": "minecraft-7796", "package": "minecraft", "alive": True},
                ]
            }

        def stop(self, instance: str):
            stopped.append(instance)
            return {"instance": instance, "stopped": True}

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="claude", timeout=1.0)

    monkeypatch.setattr(ws_mod, "_run_with_log_trail", boom)
    monkeypatch.setattr(host_mod, "host", lambda: FakeHost())

    builder = WorkspaceBuilder(tmp_path)
    code = builder.launch("claude", prompt="build it", interactive=False, timeout_s=1.0)
    assert code == 124
    assert stopped == ["balatro-7795", "minecraft-7796"]


def test_format_stream_event_clean_trail():
    from vidyagym.builder.workspace import _format_stream_event

    ev = {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "text", "text": "Checking game files.\nMore detail."},
                {"type": "tool_use", "name": "Bash", "input": {"command": "vidyagym games list\necho hi"}},
                {"type": "tool_use", "name": "Write", "input": {"file_path": "bridge/mod.lua"}},
            ]
        },
    }
    lines = _format_stream_event(ev)
    assert lines == [
        "agent: Checking game files.",
        "Bash: vidyagym games list",
        "Write: bridge/mod.lua",
    ]
    res = _format_stream_event(
        {"type": "result", "subtype": "success", "num_turns": 42, "total_cost_usd": 3.5, "duration_ms": 95000}
    )
    assert res == ["result: success turns=42 cost=$3.50 duration=95s"]


def test_format_report_hides_unclaimed_skipped_checks():
    from vidyagym.checks import format_report
    from vidyagym.schemas import CheckResult, CheckStatus, CheckTier, Report

    report = Report(
        checks=[
            CheckResult(name="reset", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
            CheckResult(
                name="reset_fingerprint",
                status=CheckStatus.SKIPPED,
                tier=CheckTier.CLAIMED,
                detail="adapter does not claim seeded_reset",
            ),
            CheckResult(name="frame_rate", status=CheckStatus.PASSED, tier=CheckTier.CLAIMED),
            CheckResult(name="agent_runs", status=CheckStatus.WARNED, tier=CheckTier.ADVISORY),
        ],
    )
    rendered = "\n".join(format_report(report))
    assert "reset_fingerprint" not in rendered
    assert "frame_rate" in rendered
    assert "agent_runs" in rendered


def test_env_sample_action_and_info_legal_actions():
    import gymnasium as gym
    import numpy as np
    from vidyagym.gym.actions import ActionConfig, DiscreteActions
    from vidyagym.gym.contracts import Observed, ResetResult, TaskResult
    from vidyagym.gym.env import VidyaEnv
    from vidyagym.gym.rollout import Rollout
    from vidyagym.schemas import AdapterConfig, CapabilitySet

    class DummyAdapter:
        action_space = gym.spaces.Dict(
            {"move": gym.spaces.Discrete(5), "aim": gym.spaces.Box(-1.0, 1.0, (1,), np.float32)}
        )
        observation_space = gym.spaces.Dict(
            {"state": gym.spaces.Dict({"turn": gym.spaces.Discrete(10)})}
        )
        capabilities = CapabilitySet()
        noop_action = {"move": 0, "aim": np.array([0.0], np.float32)}

        def __init__(self):
            self.turn = 0

        def reset(self, *, seed=None, options=None):
            self.turn = 0
            return ResetResult(
                observation={"state": {"turn": 0}}, tick=0, epoch=1, fingerprint="fp0"
            )

        def act(self, action, *, ticks=None):
            self.turn += 1
            return self.turn

        def observe(self, *, ready_after=None, pixels=True):
            return Observed(
                observation={"state": {"turn": min(self.turn, 9)}},
                t=float(self.turn),
                tick=self.turn,
                epoch=1,
            )

        def close(self):
            pass

    class LegalTask:
        name = "legal"
        max_steps = 5

        def reset_options(self, seed=None):
            return {}

        def begin(self, reset):
            pass

        def describe(self, state):
            return f"turn {state['turn']}"

        def evaluate(self, transition):
            return TaskResult(reward_terms={"step": 0.1}, terminated=False)

        def legal_actions(self, observation):
            return {
                "a": ({"move": 2, "aim": np.array([1.0], np.float32)}, "move 2"),
                "b": ({"move": 4, "aim": np.array([-1.0], np.float32)}, "move 4"),
            }

    raw = VidyaEnv(
        DummyAdapter(), LegalTask(), AdapterConfig(game="dummy", task="legal", timing={"until": "lockstep"})
    )
    env = DiscreteActions(raw, ActionConfig(bins=3))
    env.action_space.seed(7)
    obs, info = env.reset(seed=7)
    assert "legal_actions" in info
    assert set(info["legal_actions"]) == {"a", "b"}
    assert env.legal_actions == info["legal_actions"]
    for _ in range(10):
        a = env.sample_action()
        assert a["move"] in (2, 4)
        assert int(a["aim"]) in (0, 2)

    ep = Rollout(env).run(seed=7, cap=3)
    assert ep.steps == 3
    assert all(a["move"] in (2, 4) for a in ep.actions)
    env.close()
