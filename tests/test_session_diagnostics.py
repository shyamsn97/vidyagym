"""Session diagnostics come from the recorded rollout, never from an extra game call."""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from typer.testing import CliRunner

from vidyagym.cli import app
from vidyagym.gym import session
from vidyagym.gym.timing import Timing
from vidyagym.schemas import CapabilitySet


@pytest.fixture
def opened(tmp_path):
    game = session.Session(
        "dummy/counter", 0, str(tmp_path / "run.json"),
        {"timing": {"until": "ready"}}, str(tmp_path / "frames"),
    )
    try:
        yield game
    finally:
        game.env.close()


def test_repeat_stops_at_terminal_and_status_does_not_play_or_record(opened, monkeypatch):
    initial = opened.handle({"cmd": "observe"})
    assert initial["named_state"] == initial["state"] == {"counter": [0]}
    assert initial["last_reward"] is initial["repeat"] is initial["progress"] is None
    assert initial["actions"]["space"] == {"agent_0": "Discrete(3)"}
    assert initial["actions"]["noop"] == {"agent_0": 0}
    opened.handle({"cmd": "step", "action": 1})
    final = opened.handle({"cmd": "step", "action": {"agent_0": 1}, "repeat": 9})
    assert final["done"] and final["success"] and final["step"] == 3
    assert final["progress"] == 1
    assert final["reward"] == final["repeat"]["reward"] == pytest.approx(1.2)
    assert final["last_reward"] == pytest.approx(1.1)
    assert final["total"] == pytest.approx(1.3)
    assert final["reward_terms"] == {"progress": 0.1, "success": 1.0}
    assert final["repeat"]["steps"] == 2
    assert final["repeat"]["reward_terms"] == pytest.approx({"progress": 0.2, "success": 1})
    assert final["reward_term_totals"] == pytest.approx({"progress": 0.3, "success": 1})
    assert [e["seq"] for e in final["events"]] == [2]
    assert [e["seq"] for e in final["repeat"]["events"]] == [1, 2]
    assert Path(final["frame"]).read_bytes().startswith(b"\x89PNG")
    text = "\n".join(session.format_reply(final))
    assert "END task_success success=True" in text
    assert "CounterChanged" in text and "repeat" in text and "episode" in text

    adapter = opened.env.unwrapped.adapter
    with monkeypatch.context() as patch:
        for name in ("act", "observe", "reset"):
            patch.setattr(adapter, name, lambda *a, **kw: pytest.fail("status touched game"))
        for _ in range(2):
            assert opened.handle({"cmd": "observe"}) == {**final, "reward": 0.0}
    reset = opened.handle({"cmd": "reset", "seed": 2})
    assert reset["step"] == reset["total"] == 0
    assert reset["repeat"] is reset["last_reward"] is None
    assert not reset["events"] and not reset["reward_terms"] and not reset["reward_term_totals"]
    record = json.loads(Path(reset["saved"]).read_text())
    assert record["actions"] == [{"agent_0": 1}] * 3
    assert [line["type"] for line in record["trace"]] == ["header", "reset", "step", "step", "step"]
    assert record["trace"][-1]["observation"] == {
        "agent_0": {"state": final["state"], "text": final["text"]}
    }
    assert record["trace"][-1]["reward_terms"] == final["reward_terms"]


def test_noop_and_compact_status_keep_zero_progress_and_full_state(opened):
    step = opened.handle({"cmd": "step", "action": {}})
    assert step["progress"] == step["last_reward"] == 0
    assert step["events"] == step["repeat"]["events"] == []
    opened.rollout.observation = np.arange(500)
    status = opened.handle({"cmd": "observe"})
    assert status["state"] == list(range(500)) and status["named_state"] is None
    lines = session.format_reply(status)
    assert "progress: 0.0" in lines
    state = next(line for line in lines if line.startswith("state:"))
    assert len(state) < 200 and state.endswith("…")


class _Views(gym.Env):
    """Two POVs, distinct state schemas, and metadata split between shared and agent info."""

    agents = ("left", "right")
    action_space = gym.spaces.Dict({a: gym.spaces.Discrete(2) for a in agents})
    noop_action = {"left": 0, "right": 0}
    adapter = SimpleNamespace(state_names={"left": ("x", "y"), "right": ("u", "v")})
    task = SimpleNamespace()
    timing_config = Timing(until="ready")
    capabilities = CapabilitySet()

    def reset(self, **kwargs):
        self.steps = 0
        self.obs = {
            aid: {
                "state": np.array([i, i + 1], dtype=np.float32),
                "text": f"view {i}",
                "pixels": np.full((2, 2, 3), i, np.uint8),
            }
            for i, aid in enumerate(self.agents)
        }
        return self.obs, {
            "__common__": {
                "reset": {"privileged": {"hidden": np.int32(42)}, "unrelated": "omit"},
                "legal_actions": {"wait": (self.noop_action, "Wait")},
            },
        }

    def step(self, action):
        self.steps += 1
        assert action == {"left": 1, "right": 0}
        info = {
            "__common__": {
                "reward_terms": {"left": {"score": 2}, "right": {"score": -1}},
                "progress": {"left": 0.5, "right": 0.0},
                "action_mask": {"left": np.array([0, 1], dtype=np.int8)},
                "events": [{"kind": "move", "seq": self.steps}],
            },
            "left": {"privileged": {"hidden": np.array([9])}},
            "right": {"privileged": {"hidden": 0}},
        }
        return self.obs, {"left": 2, "right": -1}, {"__all__": False}, {"__all__": False}, info


def test_cli_multi_agent_diagnostics_only_debug_on_json_status(tmp_path, monkeypatch):
    env = _Views()
    monkeypatch.setattr("vidyagym.gym.api.make", lambda *a, **kw: env)
    game = session.Session("dummy/counter", 0, str(tmp_path / "run.json"), {}, str(tmp_path))
    monkeypatch.setattr(session, "open_session", lambda *a, **kw: str(game.record))
    monkeypatch.setattr(session, "request", game.handle)
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, ["session", *args])
        assert result.exit_code == 0, result.exception
        assert "omit" not in result.stdout
        if args != ("status", "--json"):
            assert "hidden" not in result.stdout and "privileged" not in result.stdout
        return json.loads(result.stdout) if "--json" in args else result.stdout

    try:
        start = invoke("start", "dummy/counter", "--json")
        assert start["text"] == {"left": "view 0", "right": "view 1"}
        assert start["state"] == {"left": [0, 1], "right": [1, 2]}
        assert start["named_state"] == {"left": {"x": 0, "y": 1}, "right": {"u": 1, "v": 2}}
        assert start["actions"]["legal_actions"]["wait"] == [env.noop_action, "Wait"]
        assert start["frame"] == start["frames"]["left"]
        assert len({Path(p).read_bytes() for p in start["frames"].values()}) == 2
        assert invoke("status", "--json")["debug"] == {"privileged": {"hidden": 42}}
        assert env.steps == 0
        step = invoke("step", '{"left":1}', "--repeat", "2", "--json")
        assert step["last_agent_rewards"] == {"left": 2, "right": -1}
        assert step["reward_terms"] == {"left.score": 2, "right.score": -1}
        assert step["reward_term_totals"] == step["repeat"]["reward_terms"] == {
            "left.score": 4, "right.score": -2,
        }
        assert step["agent_returns"] == step["repeat"]["agent_returns"] == {"left": 4, "right": -2}
        assert step["progress"] == {"left": 0.5, "right": 0.0}
        assert step["actions"]["action_mask"] == {"left": [0, 1]}
        assert "legal_actions" not in step["actions"]
        assert "move" in invoke("status")
        status = invoke("status", "--json")
        assert status["debug"]["privileged"] == {"left": {"hidden": [9]}, "right": {"hidden": 0}}
        assert "hidden" not in "\n".join(session.format_reply(status))
        assert env.steps == 2
        assert all(set(view) == {"state", "text", "pixels"} for view in env.obs.values())
        assert invoke("reset", "--json")["saved"] == str(tmp_path / "run.json")
    finally:
        game.env.close()


@pytest.mark.parametrize("names", [None, ("a",), ("a", "a"), ("x", "y")])
def test_flat_vector_missing_metadata_and_pixels(opened, names):
    opened.rollout.observation = {"text": "flat", "state": np.array([3, 4])}
    opened.rollout.info = {} if names is None else {"state_names": names}
    reply = opened.handle({"cmd": "observe", "debug": True})
    assert reply["frame"] is None and "debug" not in reply
    assert reply["state"] == [3, 4]
    assert reply["named_state"] == ({"x": 3, "y": 4} if names == ("x", "y") else None)
    text = "\n".join(session.format_reply(reply))
    assert ('"x": 3' if reply["named_state"] else "[3, 4]") in text
