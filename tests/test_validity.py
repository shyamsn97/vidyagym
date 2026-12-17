"""Task validity: do-nothing, random play, and agent runs each catch the task meant for them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from typer.testing import CliRunner

from tests.test_bridge import jump_course, write_package
from vidyagym.cli import app
from vidyagym.gym.adapters.plugin import CAPABILITIES, TIMING, CounterTask, DummyAdapter
from vidyagym.gym.contracts import SimplePlugin
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.qualification import qualify, validity_checks
from vidyagym.gym.rollout import Rollout
from vidyagym.gym.wrappers import Record
from vidyagym.runtime.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.schemas import AdapterConfig, TaskResult


def counter_env(task) -> VidyaEnv:
    config = AdapterConfig(game="dummy", task="counter", timing=TIMING)
    return VidyaEnv(DummyAdapter(config), task, config, capabilities=CAPABILITIES)


def win(task, seed: int = 0, waits: int = 0) -> dict:
    """What `vidyagym session` records when an agent presses 1 until the counter task is won,
    doing nothing `waits` times before each press: the actions, rewards, and the timed trace."""

    env = counter_env(task)
    env = trace = Record(env, environment="dummy/counter", frames=True)
    rollout = Rollout(env)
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


def warned(task, runs=None) -> set[str]:
    return {name for name, status in statuses(task, runs).items() if status == "warned"}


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


@pytest.mark.slow
def test_sound_task_passes_every_check():
    assert set(statuses(CounterTask()).values()) == {"passed"}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("task", "check"),
    [
        (Sparse(), "dense_reward"),
        (SparseWithTimeCost(), "dense_reward"),
        (Farmable(), "agent_runs"),
    ],
    ids=["sparse", "sparse-with-time-cost", "farmable"],
)
def test_advisory_task_issues_warn_without_failing(task, check):
    assert check in warned(task)
    assert check not in failed(task)


@pytest.mark.slow
def test_runs_spent_waiting_for_the_game_warn():
    assert "decisions_matter" not in warned(CounterTask(), runs=[win(CounterTask())])
    waited = win(CounterTask(), waits=2)
    assert waited["success"]
    assert "decisions_matter" in warned(CounterTask(), runs=[waited])
    assert "decisions_matter" not in failed(CounterTask(), runs=[waited])


RELOADABLE = """\
from vidyagym.gym.adapters.plugin import CounterTask, DummyAdapter, DummyPlugin
from vidyagym.gym.contracts import SimplePlugin


class Task(CounterTask):
    def __init__(self):
        super().__init__(target={target})


PLUGIN = SimplePlugin(DummyPlugin().descriptor, adapter=DummyAdapter, tasks={{"counter": Task}})
"""


def test_session_reset_reloads_edited_package_code(tmp_path, monkeypatch):
    import importlib
    import sys

    from vidyagym.gym.session import Session

    (tmp_path / "reloadme").mkdir()
    source = tmp_path / "reloadme" / "__init__.py"
    source.write_text(RELOADABLE.format(target=3))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.delitem(sys.modules, "reloadme", raising=False)

    def find(adapter_id):
        return importlib.import_module("reloadme").PLUGIN

    monkeypatch.setattr("vidyagym.gym.api.get_plugin", find)
    monkeypatch.setattr("vidyagym.gym.registry.get_plugin", find)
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


@pytest.mark.slow
def test_runs_with_other_code_or_options_are_ignored(tmp_path, monkeypatch):
    from vidyagym.gym.session import load_runs
    from vidyagym.package.package import code_version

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


@pytest.mark.slow
def test_agent_runs_warn_on_missing_lost_forged_and_tampered_runs():
    def detail(runs):
        checks = validity_checks(lambda: counter_env(CounterTask()), runs=runs)
        return next(c for c in checks if c.name == "agent_runs")

    lost = {**win(CounterTask()), "actions": [2, 2], "rewards": [-0.1, -0.1], "success": False}
    forged = {**win(CounterTask()), "recorded_by": "me"}
    untimed = {k: v for k, v in win(CounterTask()).items() if k != "trace"}
    for runs in ([], [lost], [forged], [untimed]):
        assert detail(runs).status.value == "warned", runs
    tampered = {**win(CounterTask()), "rewards": [5.0, 5.0, 5.0]}
    assert "replaying" in detail([tampered]).detail
    unordered = win(CounterTask())
    step = next(line for line in unordered["trace"] if line["type"] == "step")
    step["action_seq"] = 7
    assert "trace verify failed sequence" in detail([unordered]).detail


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


@pytest.mark.slow
@pytest.mark.parametrize(
    ("faults", "status"), [(set(), "passed"), ({"ignore_course"}, "warned")]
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
        monkeypatch.setattr("vidyagym.gym.api.get_plugin", lambda adapter_id: plugin)
        report = qualify("fakejump/cross", options={"attach": True}, validity=False)
    checks = {check.name: check for check in report.checks}
    assert checks["spec_drives_world"].status.value == status, checks[
        "spec_drives_world"
    ].detail
    assert report.passed, report.model_dump()


@pytest.mark.slow
def test_constant_text_warns_qualify(monkeypatch):
    monkeypatch.setattr(CounterTask, "describe", lambda self, state: "a counter")
    report = qualify("dummy/counter", validity=False)
    warned_checks = [c.name for c in report.checks if c.status.value == "warned"]
    assert warned_checks == ["text_follows_state"]
    assert report.passed


@pytest.mark.slow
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
    assert caught.exit_code == 0
    assert "WARN    agent_runs" in caught.stdout
    assert f"recording {hidden.name} is missing" in caught.stdout
    hidden.write_text(json.dumps({**abandoned, "actions": [1]}))
    caught = runner.invoke(app, ["qualify", "dummy/counter"])
    assert caught.exit_code == 0
    assert "was changed after it was recorded" in caught.stdout


def test_qualify_only_runs_selected_checks():
    report = qualify("dummy/counter", only=["reset", "close_idempotent"])
    assert report.passed
    assert [c.name for c in report.checks] == ["reset", "close_idempotent"]


def test_qualify_only_rejects_unknown_check():
    with pytest.raises(ValueError, match="unknown check"):
        qualify("dummy/counter", only=["not_a_real_check"])


def test_play_plan_accepts_existing_recording(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recording = tmp_path / "win.json"
    recording.write_text(json.dumps(win(CounterTask())), encoding="utf-8")
    runner = CliRunner()
    replayed = runner.invoke(
        app, ["play", "dummy/counter", "--plan", str(recording), "--seed", "0"]
    )
    assert replayed.exit_code == 0, replayed.stdout
    assert "success=True" in replayed.stdout


def test_run_store_ignores_execution_only_options(tmp_path):
    from vidyagym.gym.evidence import RunStore

    store = RunStore(tmp_path)
    rec = tmp_path / "teacher.json"
    rec.write_text(json.dumps({"success": True, "rewards": [1.0, 2.0]}), encoding="utf-8")
    store.append(
        rec,
        environment="ror2/stage",
        code="abc123",
        options={"task_kwargs": {"objective": "activate", "max_steps": 480}},
    )

    loaded, skipped = store.load(
        "ror2/stage",
        options={
            "speed": 3.0,
            "fps": 60,
            "timing": {"step_hz": 60},
            "task_kwargs": {"objective": "activate", "max_steps": 480},
        },
    )
    assert len(loaded) == 1 and skipped == 0

    sel = store.select_for_qualification(
        "ror2/stage",
        current_code="abc123",
        options={"task_kwargs": {"objective": "stage_clear"}},
    )
    assert sel.active == () and sel.skipped_options == 1


def test_idle_reward_breakdown_uses_scored_episode_without_replaying():
    from vidyagym.checks import Fail
    from vidyagym.gym.qualification.validity import Episode, TaskValidity, _Evidence

    suite = TaskValidity(factory=lambda: pytest.fail("must not reset again"))
    suite._evidence = _Evidence(
        noop=Episode(seed=500, rewards=[0, 1.2, -0.2], reward_term_hits={"drift": 1, "damage": 1},
                     reward_term_totals={"drift": 1.2, "damage": -0.2}),
        random=[Episode(seed=1, rewards=[0])], runs=[], replayed=[], steps_per_s=5,
    )
    with pytest.raises(Fail, match=r"steps=3.*drift=\+1.2"):
        suite.random_signal()
    measured = suite.measurements()
    assert measured["do_nothing_return"] == 1
    assert measured["do_nothing"] == {
        "seed": 500, "steps": 3, "first_positive_step": 2, "agent_returns": {},
        "reward_term_hits": {"drift": 1, "damage": 1},
        "reward_term_totals": {"drift": 1.2, "damage": -0.2},
    }


def test_agent_runs_accepts_live_teacher_win_without_recorded_runs():
    from vidyagym.gym.qualification.validity import Episode, TaskValidity, ValidityConfig, _Evidence

    def make_suite(teacher_ep: Episode) -> TaskValidity:
        suite = TaskValidity(
            factory=lambda: None,  # type: ignore[arg-type]
            config=ValidityConfig(require_solvable=True),
            runs=(),
        )
        suite._evidence = _Evidence(
            noop=Episode(policy="noop", seed=0, rewards=[0.0, 0.0], terminated=False, truncated=True, success=False),
            random=[
                Episode(policy="random", seed=1, rewards=[-1.0, -1.0], terminated=False, truncated=True, success=False)
            ],
            runs=[],
            replayed=[],
            steps_per_s=10.0,
            teacher=[teacher_ep],
        )
        return suite

    passing = make_suite(
        Episode(policy="teacher", seed=500, rewards=[10.0, 40.0], terminated=True, truncated=False, success=True)
    )
    res = passing.agent_runs()
    assert res == {"runs": 1.0, "wins": 1.0, "min_win": 50.0}

    failing = make_suite(
        Episode(policy="teacher", seed=500, rewards=[1.0, 2.0], terminated=False, truncated=True, success=False)
    )
    with pytest.raises(Exception, match="0 wins"):
        failing.agent_runs()
