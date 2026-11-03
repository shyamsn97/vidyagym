"""Task validity: do-nothing, random play, and agent runs each catch the task meant for them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.test_bridge import jump_course, write_package
from vidyagym.adapters.dummy.plugin import TIMING, CAPABILITIES, CounterTask, DummyAdapter
from vidyagym.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.cli import app
from vidyagym.package.traces import TraceRecorder
from vidyagym.qualification import qualify, validity_checks
from vidyagym.rollout import Rollout
from vidyagym.runtime import SimplePlugin, VidyaEnv
from vidyagym.schemas import AdapterConfig, TaskResult


def counter_env(task) -> VidyaEnv:
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    return VidyaEnv(DummyAdapter(config), task, config, capabilities=CAPABILITIES)


def win(task, seed: int = 0, waits: int = 0) -> dict:
    """What `vidyagym session` records when an agent presses 1 until the counter task is won,
    doing nothing `waits` times before each press: the actions, rewards, and the timed trace."""

    env = counter_env(task)
    trace = TraceRecorder(env, "dummy/counter", frames=True)
    rollout = Rollout(env, [trace])
    episode = rollout.reset(seed, policy="agent")
    while not episode.done:
        for action in [0] * waits + [1]:
            rollout.step(action)
            if episode.done:
                break
    env.close()
    return {
        "environment": "dummy/counter",
        "seed": seed,
        "actions": episode.actions,
        "rewards": episode.rewards,
        "success": episode.success,
        "recorded_by": "vidyagym session test",
        "trace": trace.lines,
    }


def statuses(task, runs=None) -> dict[str, str]:
    runs = [win(task)] if runs is None else runs
    checks = validity_checks(lambda: counter_env(task), runs=runs)
    return {check.name: check.status.value for check in checks}


def failed(task, runs=None) -> set[str]:
    return {name for name, status in statuses(task, runs).items() if status == "failed"}


class PaysForWaiting(CounterTask):
    def evaluate(self, transition):
        result = super().evaluate(transition)
        return replace(result, reward_terms={**result.reward_terms, "alive": 0.05})


class Sparse(CounterTask):
    def evaluate(self, transition):
        result = super().evaluate(transition)
        return replace(result, reward_terms={"success": result.reward_terms["success"]})


class SparseWithTimeCost(CounterTask):
    def evaluate(self, transition):
        result = super().evaluate(transition)
        return replace(
            result,
            reward_terms={"success": result.reward_terms["success"], "time": -0.001},
        )


class Farmable(CounterTask):
    def evaluate(self, transition):
        result = super().evaluate(transition)
        moved = sum(abs(e.payload["new"] - e.payload["old"]) for e in transition.events)
        return replace(
            result,
            reward_terms={
                "moved": 0.5 * moved,
                "success": result.reward_terms["success"],
            },
        )


def test_sound_task_passes_every_check():
    assert set(statuses(CounterTask()).values()) == {"passed"}


@pytest.mark.parametrize(
    ("task", "check"),
    [
        (PaysForWaiting(), "do_nothing"),
        (Sparse(), "dense_reward"),
        (SparseWithTimeCost(), "dense_reward"),
        (Farmable(), "agent_runs"),
        (CounterTask(target=1), "not_trivial"),
    ],
    ids=["pays-for-waiting", "sparse", "sparse-with-time-cost", "farmable", "trivial"],
)
def test_broken_task_is_caught(task, check):
    assert check in failed(task)


def test_runs_spent_waiting_for_the_game_fail():
    assert "decisions_matter" not in failed(CounterTask(), runs=[win(CounterTask())])
    waited = win(CounterTask(), waits=2)
    assert waited["success"]
    assert "decisions_matter" in failed(CounterTask(), runs=[waited])


RELOADABLE = """\
from vidyagym.adapters.dummy.plugin import CounterTask, DummyAdapter, DummyPlugin
from vidyagym.runtime import SimplePlugin


class Task(CounterTask):
    def __init__(self):
        super().__init__(target={target})


PLUGIN = SimplePlugin(DummyPlugin().descriptor, adapter=DummyAdapter, tasks={{"counter": Task}})
"""


def test_session_reset_reloads_edited_package_code(tmp_path, monkeypatch):
    import importlib
    import sys

    from vidyagym.session import Session

    (tmp_path / "reloadme").mkdir()
    source = tmp_path / "reloadme" / "__init__.py"
    source.write_text(RELOADABLE.format(target=3))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.delitem(sys.modules, "reloadme", raising=False)

    def find(adapter_id):
        return importlib.import_module("reloadme").PLUGIN

    monkeypatch.setattr("vidyagym.api.get_plugin", find)
    monkeypatch.setattr("vidyagym.registry.get_plugin", find)
    session = Session(
        "dummy/counter", 0, str(tmp_path / "runs" / "r.json"), {}, str(tmp_path / "f")
    )
    try:
        assert session.env.unwrapped.task.target == 3
        source.write_text(RELOADABLE.format(target=5))
        assert session.handle({"cmd": "reset"})["rebuilt"]
        assert session.env.unwrapped.task.target == 5
        assert not session.handle({"cmd": "reset"})["rebuilt"]
    finally:
        session.env.close()
        sys.modules.pop("reloadme", None)


def test_runs_with_other_code_or_options_are_ignored(tmp_path, monkeypatch):
    from vidyagym.session import code_version, load_runs

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["session", "start", "dummy/counter"]).exit_code == 0
    runner.invoke(app, ["session", "step", "1", "--repeat", "5"])
    reset = runner.invoke(app, ["session", "reset", "-o", "task_kwargs={target: 2}"])
    assert "reloaded the package code and options" in reset.stdout, reset.stdout
    runner.invoke(app, ["session", "step", "1", "--repeat", "5"])
    assert runner.invoke(app, ["session", "end"]).exit_code == 0
    runs_dir, code = Path("evidence/runs"), code_version("dummy/counter")
    runs, outdated = load_runs(runs_dir, "dummy/counter", code=code, options={})
    assert len(runs) == 1 and outdated == 1
    runs, outdated = load_runs(runs_dir, "dummy/counter", code="older", options={})
    assert runs == [] and outdated == 2


def test_agent_runs_are_required():
    assert "agent_runs" in failed(CounterTask(), runs=[])


def test_failed_agent_runs_do_not_count():
    lost = {
        **win(CounterTask()),
        "actions": [2, 2],
        "rewards": [-0.1, -0.1],
        "success": False,
    }
    assert "agent_runs" in failed(CounterTask(), runs=[lost])


def test_tampered_recording_fails_replay():
    tampered = {**win(CounterTask()), "rewards": [5.0, 5.0, 5.0]}
    checks = validity_checks(lambda: counter_env(CounterTask()), runs=[tampered])
    detail = next(c.detail for c in checks if c.name == "agent_runs")
    assert "replaying" in detail


def test_recordings_must_come_from_vidyagym():
    forged = {**win(CounterTask()), "recorded_by": "me"}
    assert "agent_runs" in failed(CounterTask(), runs=[forged])


def test_recorded_trace_must_verify():
    run = win(CounterTask())
    step = next(line for line in run["trace"] if line["type"] == "step")
    step["action_seq"] = 7
    checks = validity_checks(lambda: counter_env(CounterTask()), runs=[run])
    detail = next(c.detail for c in checks if c.name == "agent_runs")
    assert "trace verify failed sequence" in detail
    untimed = {k: v for k, v in win(CounterTask()).items() if k != "trace"}
    assert "agent_runs" in failed(CounterTask(), runs=[untimed])


class Cross:
    id = "cross"
    max_steps = 40

    def __init__(self, length=12):
        self.length = length

    def reset_options(self, seed=None):
        self.course = jump_course(seed, self.length)
        return {"course": self.course}

    def begin(self, initial):
        self.best = float(initial.observation["state"]["x"])

    def describe(self, state):
        x = float(state["x"])
        ahead = [g - x for g in self.course["gaps"] if g > x]
        gap = f"next gap in {ahead[0]:.1f}" if ahead else "no gaps left"
        return f"x={x:.1f} of {self.course['length']}, {gap}"

    def evaluate(self, transition):
        x = float(transition.observation["state"]["x"])
        length = self.course["length"]
        kinds = {event.kind for event in transition.events}
        success, fell = "goal_reached" in kinds, "fell" in kinds
        gained, self.best = max(0.0, x - self.best), max(self.best, x)
        return TaskResult(
            {
                "progress": gained / length,
                "goal": 1.0 if success else 0.0,
                "fell": -1.0 * fell,
            },
            terminated=success or fell,
            reason="goal" if success else ("fell" if fell else None),
            progress=x / length,
            success=success,
        )


@pytest.mark.parametrize(
    ("faults", "status"), [(set(), "passed"), ({"ignore_course"}, "failed")]
)
def test_bridge_must_build_the_spec_the_task_sends(
    tmp_path, monkeypatch, faults, status
):
    with FakeBridgeServer(faults=faults) as server:
        plugin = SimplePlugin.from_manifest(
            write_package(tmp_path, port=server.port),
            observation_space=OBSERVATION_SPACE,
            action_space=ACTION_SPACE,
            tasks={"cross": Cross},
            noop_action={"move": 0, "jump": 0},
        )
        monkeypatch.setattr("vidyagym.api.get_plugin", lambda adapter_id: plugin)
        report = qualify("fakejump/cross", options={"attach": True}, validity=False)
    checks = {check.name: check for check in report.checks}
    assert checks["spec_drives_world"].status.value == status, checks[
        "spec_drives_world"
    ].detail
    if status == "passed":
        assert report.passed, report.model_dump()


def test_constant_text_fails_qualify(monkeypatch):
    monkeypatch.setattr(CounterTask, "describe", lambda self, state: "a counter")
    report = qualify("dummy/counter", validity=False)
    failed_checks = [c.name for c in report.checks if c.status.value == "failed"]
    assert failed_checks == ["text_follows_state"]


def test_session_records_a_run_that_qualify_accepts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    started = runner.invoke(app, ["session", "start", "dummy/counter", "--seed", "0"])
    assert started.exit_code == 0, started.stdout
    assert "The counter is 0" in started.stdout
    assert runner.invoke(app, ["session", "step", "0"]).exit_code == 0
    retried = runner.invoke(app, ["session", "reset"])
    assert retried.exit_code == 0, retried.stdout
    abandoned = json.loads(Path(retried.stdout.split("saved: ")[1].strip()).read_text())
    assert not abandoned["success"] and abandoned["actions"] == [0]
    stepped = runner.invoke(app, ["session", "step", "1", "--repeat", "5"])
    assert stepped.exit_code == 0, stepped.stdout
    assert "END task_success success=True" in stepped.stdout
    frame = stepped.stdout.split("frame: ")[1].split()[0]
    assert open(frame, "rb").read(4) == b"\x89PNG"
    ended = runner.invoke(app, ["session", "end"])
    assert ended.exit_code == 0, ended.stdout
    record = json.loads((tmp_path / ended.stdout.strip()).read_text())
    assert record["success"] and record["actions"] == [1, 1, 1, 1]
    header = record["trace"][0]
    assert header["type"] == "header" and header["timing"]["step_hz"] == TIMING["step_hz"]
    verified = runner.invoke(app, ["trace", "verify", ended.stdout.strip()])
    assert verified.exit_code == 0, verified.stdout
    qualified = runner.invoke(app, ["qualify", "dummy/counter"])
    assert qualified.exit_code == 0, qualified.stdout
    assert "PASSED  agent_runs" in qualified.stdout

    hidden = Path(retried.stdout.split("saved: ")[1].strip())
    hidden.rename(tmp_path / "elsewhere.json")
    caught = runner.invoke(app, ["qualify", "dummy/counter"])
    assert caught.exit_code == 1
    assert f"recording {hidden.name} is missing" in caught.stdout
    hidden.write_text(json.dumps({**abandoned, "actions": [1]}))
    caught = runner.invoke(app, ["qualify", "dummy/counter"])
    assert "was changed after it was recorded" in caught.stdout
