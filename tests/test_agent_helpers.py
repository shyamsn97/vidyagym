"""Agent helpers: categorical actions, policies, trace tools, bridge send, and the fixes they
came with (docs/AGENT_HELPERS.md)."""

from __future__ import annotations

import json
import string
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from typer.testing import CliRunner

from tests.test_validity import counter_env, win
from vidyagym.adapters.dummy.plugin import CAPABILITIES, TIMING, CounterTask, DummyAdapter
from vidyagym.bridge.fake import FakeBridgeServer
from vidyagym.cli import app
from vidyagym.package import tracetools
from vidyagym.package.docs import space_text
from vidyagym.package.traces import (
    TraceRecorder,
    frames_path,
    read_trace,
    replay,
    restart_episodes,
)
from vidyagym.package.verify import verify_trace
from vidyagym.policies import legal_actions, legal_policy, load_policy
from vidyagym.policies.jev import jev
from vidyagym.rollout import Rollout
from vidyagym.runtime import VidyaEnv
from vidyagym.runtime.actions import (
    ActionConfig,
    ActionConfigError,
    ActionMap,
    DiscreteActions,
    resolve_actions,
)
from vidyagym.schemas import AdapterConfig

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


def test_even_bins_and_uniform_spacing_still_have_zero():
    config = ActionConfig.from_dict({"bins": 4, "spacing": "uniform"})
    table = config.table("yaw", LOOK["yaw"])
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


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"bins": 1}, "bins"),
        ({"spacing": "log"}, "spacing"),
        ({"axes": {"yaw": {"low": 3, "high": 1}}}, "low"),
        ({"colour": 1}, "unknown"),
    ],
)
def test_bad_action_config_is_rejected(data, match):
    with pytest.raises(ActionConfigError, match=match):
        ActionConfig.from_dict(data)


def test_vector_and_unbounded_boxes_are_rejected():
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


def test_env_exposes_bins_and_sends_values():
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    adapter = Looker(config)
    env = VidyaEnv(adapter, CounterTask(), config, capabilities=CAPABILITIES)
    try:
        assert env.action_space["yaw"] == gym.spaces.Discrete(11)
        noop = env.noop_action
        assert env.action_space.contains(noop)
        assert env.action_map.decode(noop)["yaw"] == 0.0
        env.reset(seed=0)
        env.step({**noop, "yaw": 10})
        env.step(noop)
        assert any(float(sent["yaw"]) == 10.0 for sent in adapter.sent)
        assert all(LOOK.contains(sent) for sent in adapter.sent)
    finally:
        env.close()


def test_trace_header_records_the_tables():
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    env = VidyaEnv(Looker(config), CounterTask(), config, capabilities=CAPABILITIES)
    trace = TraceRecorder(env, "dummy/counter")
    rollout = Rollout(env, [trace])
    try:
        rollout.reset(0)
        rollout.step(env.noop_action)
    finally:
        env.close()
    head = trace.lines[0]
    assert head["actions"]["bins"] == 11
    assert len(head["actions"]["tables"]["yaw"]) == 11
    assert isinstance(trace.lines[-1]["action"]["yaw"], int)


def test_manifest_rejects_bad_actions(tmp_path):
    from vidyagym.package.manifest import ManifestError, load_manifest
    from vidyagym.package.scaffold import scaffold

    root = tmp_path / "vidyagym-look"
    scaffold("look", root)
    manifest = root / "vidyagym.yaml"
    manifest.write_text(manifest.read_text() + "actions: {bins: 1}\n")
    with pytest.raises(ManifestError, match="bins"):
        load_manifest(root)
    manifest.write_text(manifest.read_text().replace("actions: {bins: 1}", "actions: {bins: 7}"))
    assert load_manifest(root).descriptor().actions == {"bins": 7}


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
    trace = TraceRecorder(env, "dummy/counter", frames=True)
    rollout = Rollout(env, [trace])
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


def test_render_without_frames_says_how_to_record_them(tmp_path):
    trace = tmp_path / "t.jsonl"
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
        self.answer, self.calls, self.loop = answer, [], None

    async def choose(self, *, state, fields):
        import asyncio

        loop = asyncio.get_running_loop()
        assert self.loop in (None, loop), "an async client's connections belong to one loop"
        self.loop = loop
        self.calls.append((state, fields["action"].criteria))
        return SimpleNamespace(choice={"action": self.answer})


def test_jev_picks_from_the_legal_moves():
    env = counter_env(Moves())
    try:
        observation, _ = env.reset(seed=0)
        client = FakeJev("up")
        act = jev(env, client=client)
        assert act(observation) == 1
        assert act(observation) == 1, "later calls reuse the client's event loop"
        state, criteria = client.calls[0]
        assert "counter is 0" in state and criteria == {"up": "add one", "wait": "wait"}
        with pytest.raises(RuntimeError, match="not a legal move"):
            jev(env, client=FakeJev("down"))(observation)
    finally:
        env.close()
    plain = counter_env(CounterTask())
    try:
        with pytest.raises(RuntimeError, match="legal_actions"):
            jev(plain, client=FakeJev("up"))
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


def test_package_root_and_runs_dir_follow_the_package(tmp_path, monkeypatch):
    from vidyagym.session import package_root, runs_dir

    monkeypatch.chdir(tmp_path)
    assert runs_dir("dummy/counter") == package_root("dummy/counter") / "evidence" / "runs"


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


def test_docs_check_reports_stale_docs(tmp_path):
    from vidyagym.package.scaffold import scaffold

    root = tmp_path / "vidyagym-docs"
    scaffold("docs", root)
    assert runner.invoke(app, ["docs", str(root)]).exit_code == 0
    assert runner.invoke(app, ["docs", str(root), "--check"]).exit_code == 0
    (root / "README.md").write_text("edited\n")
    stale = runner.invoke(app, ["docs", str(root), "--check"])
    assert stale.exit_code == 1 and "README.md" in stale.output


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


def test_bridge_send_and_watch(tmp_path):
    with FakeBridgeServer() as server:
        port = str(server.port)
        hello = runner.invoke(app, ["bridge", "send", '{"cmd": "hello", "protocol": 2}', "--port", port])
        assert hello.exit_code == 0, hello.output
        assert json.loads(hello.output)["game"] == "fake-jump"
    with FakeBridgeServer() as server:
        port = str(server.port)
        frame = tmp_path / "f.png"
        observed = runner.invoke(app, ["bridge", "send", "--port", port, "--frame", str(frame)])
        assert observed.exit_code == 0, observed.output
        assert '"hash"' in observed.output and frame.is_file()
    with FakeBridgeServer() as server:
        watched = runner.invoke(
            app,
            ["bridge", "send", "--port", str(server.port), "--watch", "0.3", "--interval", "0.1"],
        )
        assert watched.exit_code == 0, watched.output
        assert watched.output.count("tick=") >= 2
    refused = runner.invoke(app, ["bridge", "send", "--port", "1"])
    assert refused.exit_code == 1 and "nothing accepts connections" in refused.output


def test_watch_flags_a_frame_that_stops_following_the_game():
    from vidyagym.bridge.tools import watch

    frame = np.zeros((2, 2, 3), np.uint8)
    replies = iter([({"frames": n}, frame) for n in range(1, 10)])
    client = SimpleNamespace(request=lambda message: next(replies))
    rows = list(watch(client, 0.0, 0.0, sleep=lambda s: None))
    assert len(rows) == 1
    client = SimpleNamespace(request=lambda message: next(replies))
    rows = []
    for row in watch(client, 10.0, 0.0, sleep=lambda s: None):
        rows.append(row)
        if len(rows) == 4:
            break
    assert [row["frozen"] for row in rows] == [False, False, True, True]
    paused = iter([({"frames": 5}, frame)] * 4)
    client = SimpleNamespace(request=lambda message: next(paused))
    rows = []
    for row in watch(client, 10.0, 0.0, sleep=lambda s: None):
        rows.append(row)
        if len(rows) == 4:
            break
    assert not any(row["frozen"] for row in rows)


def test_um_passthrough_reaches_the_knowledge_base():
    done = runner.invoke(app, ["um", "kb", "search", "no-such-game-xyz"])
    assert done.exit_code == 0, done.output
