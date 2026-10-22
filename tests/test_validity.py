"""Task-validity checks: each broken task is caught by the check meant for it."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from tests.test_bridge import jump_course, write_package
from vidyagym.adapters.dummy.plugin import CAPABILITIES, CounterTask, DummyAdapter
from vidyagym.bridge import BridgeAdapter
from vidyagym.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.cli import app
from vidyagym.package import load_manifest
from vidyagym.qualification import ValidityConfig, qualify, search, validity_checks
from vidyagym.runtime import ContractViolation, SimplePlugin, VidyaEnv
from vidyagym.schemas import AdapterConfig, TaskResult

FAST = ValidityConfig(repeats=1)


def counter_env(task) -> VidyaEnv:
    config = AdapterConfig(game="dummy", task="counter")
    return VidyaEnv(DummyAdapter(config), task, config, capabilities=CAPABILITIES)


def statuses(task, config: ValidityConfig = FAST) -> dict[str, str]:
    checks = validity_checks(lambda: counter_env(task), config)
    return {check.name: check.status.value for check in checks}


def failed(task, config: ValidityConfig = FAST) -> set[str]:
    return {
        name for name, status in statuses(task, config).items() if status == "failed"
    }


class NoProgress(CounterTask):
    def evaluate(self, transition):
        return replace(super().evaluate(transition), progress=None)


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


class LyingProgress(CounterTask):
    def evaluate(self, transition):
        return replace(super().evaluate(transition), progress=1.0)


def test_sound_task_passes_every_check():
    assert set(statuses(CounterTask()).values()) == {"passed"}


@pytest.mark.parametrize(
    ("task", "check"),
    [
        (NoProgress(), "progress_reported"),
        (PaysForWaiting(), "do_nothing"),
        (Sparse(), "dense_reward"),
        (SparseWithTimeCost(), "dense_reward"),
        (Farmable(), "success_beats_failure"),
        (LyingProgress(), "progress_truth"),
        (CounterTask(target=1), "not_trivial"),
        (CounterTask(target=11), "stretches_witnessed"),
    ],
    ids=[
        "no-progress",
        "pays-for-waiting",
        "sparse",
        "sparse-with-time-cost",
        "farmable",
        "lying",
        "trivial",
        "unreachable",
    ],
)
def test_broken_task_is_caught(task, check):
    assert check in failed(task)


def test_unreachable_stretch_is_located():
    checks = validity_checks(lambda: counter_env(CounterTask(target=11)), FAST)
    detail = next(c.detail for c in checks if c.name == "stretches_witnessed")
    assert "to success" in detail and "witness: search" in detail


def test_search_shrinks_to_the_time_budget():
    config = replace(FAST, time_budget_s=1e-3)
    checks = validity_checks(lambda: counter_env(CounterTask(target=11)), config)
    check = next(c for c in checks if c.name == "stretches_witnessed")
    assert "time budget" in check.detail and check.metrics == {}


def test_task_without_start_support_is_a_contract_violation():
    class NoStart(CounterTask):
        def reset_options(self, seed=None):
            return {}

    env = counter_env(NoStart())
    with pytest.raises(ContractViolation, match="start reset option"):
        env.reset(seed=0, options={"start": 0.5})


class Cross:
    id = "cross"
    max_steps = 40

    def __init__(self, length=12):
        self.length = length

    def reset_options(self, seed=None, start=0.0):
        self.course = jump_course(seed, self.length)
        return {"course": self.course, "start_x": round(start * self.length)}

    def begin(self, initial):
        self.best = float(initial.observation["state"]["x"])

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


def test_search_crosses_the_fake_course_with_snapshots(tmp_path):
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        config = AdapterConfig(game=manifest.id, task="cross", options={"attach": True})
        adapter = BridgeAdapter(
            manifest,
            observation_space=OBSERVATION_SPACE,
            action_space=ACTION_SPACE,
            config=config,
            noop_action={"move": 0, "jump": 0},
        )
        env = VidyaEnv(adapter, Cross(), config)
        try:
            env.reset(seed=0)
            assert env.can_snapshot
            found = search(env, seed=0, start=0.0, target=1.0, budget=5000)
        finally:
            env.close()
    assert found.success and found.progress == 1.0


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


def test_play_records_a_witness_that_qualify_replays(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"action": 1, "repeat": 3}]))
    witness = tmp_path / "witnesses" / "w.json"
    runner = CliRunner()
    played = runner.invoke(
        app,
        ["play", "dummy/counter", "--plan", str(plan), "--record", str(witness)],
    )
    assert played.exit_code == 0, played.stdout
    assert "success=True" in played.stdout
    record = json.loads(witness.read_text())
    assert record["success"] and record["actions"] == [1, 1, 1]
    qualified = runner.invoke(
        app,
        [
            "qualify",
            "dummy/counter",
            "--repeats",
            "1",
            "--witnesses",
            str(witness.parent),
        ],
    )
    assert qualified.exit_code == 0, qualified.stdout
    assert "stretches_witnessed" in qualified.stdout
