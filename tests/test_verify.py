"""`vidyagym trace verify`: a recorded rollout passes on its own, and each kind of tampering
fails the check that guards it."""

from __future__ import annotations

import copy
import json

import pytest
from typer.testing import CliRunner

from tests.test_validity import counter_env
from vidyagym.adapters.dummy.plugin import CounterTask
from vidyagym.cli import app
from vidyagym.package.traces import TraceRecorder
from vidyagym.package.verify import verify_trace
from vidyagym.rollout import Rollout


@pytest.fixture(scope="module")
def lines() -> list[dict]:
    """Two episodes of the counter task, pressing 1, 0, 1, ... with frame hashes."""

    env = counter_env(CounterTask())
    trace = TraceRecorder(env, "dummy/counter", frames=True)
    rollout = Rollout(env, [trace])
    for seed in (0, 1):
        episode = rollout.reset(seed, policy="agent")
        n = 0
        while not episode.done and n < 12:
            rollout.step(1 - n % 2)
            n += 1
    env.close()
    return trace.lines


def statuses(lines, frames=False) -> dict[str, str]:
    report = verify_trace(lines, frames=frames)
    return {check.name: check.status.value for check in report.checks}


def steps(lines) -> list[dict]:
    return [line for line in lines if line["type"] == "step"]


def tampered(lines, change) -> list[dict]:
    lines = copy.deepcopy(lines)
    change(lines)
    return lines


def test_recorded_trace_passes(lines):
    report = verify_trace(lines, frames=True)
    assert report.passed, report.failed()
    assert report.episodes == 2 and report.steps == len(steps(lines))
    assert report.environment == "dummy/counter"
    assert statuses(lines)["start"] in ("passed", "skipped")


def first_step(change):
    return lambda lines: change(steps(lines)[1])


@pytest.mark.parametrize(
    ("check", "change"),
    [
        ("replay", first_step(lambda s: s.update(reward=s["reward"] + 1))),
        ("sequence", first_step(lambda s: s.update(action_seq=s["action_seq"] + 5))),
        ("sequence", first_step(lambda s: s.update(epoch="other"))),
        ("limits", first_step(lambda s: s["timing"].update(ok=not s["timing"]["ok"]))),
        ("clock", first_step(lambda s: s.update(t=0.0))),
        ("clock", first_step(lambda s: s["timing"].update(time_step_duration=1.0, late=False))),
        ("complete", first_step(lambda s: s["timing"].pop("obs_age"))),
        ("complete", lambda lines: lines.pop(0)),
        ("fresh", lambda lines: [s["timing"].update(frame_age=1.0) for s in steps(lines)]),
    ],
)
def test_tampering_fails_its_check(lines, check, change):
    assert statuses(tampered(lines, change))[check] == "failed"


def test_frozen_frames_fail_fresh(lines):
    def freeze(lines):
        for n, line in enumerate(lines):
            if "frame" in line:
                line["frame"] = "same"
                line["observation"]["state"] = {"counter": n}

    frozen = tampered(lines, freeze)
    assert statuses(frozen)["fresh"] == "passed"
    assert statuses(frozen, frames=True)["fresh"] == "failed"
    no_hashes = tampered(lines, lambda ls: [line.pop("frame", None) for line in ls])
    assert statuses(no_hashes, frames=True)["fresh"] == "failed"


def test_start_matches_is_checked(lines):
    class Picky(CounterTask):
        def start_matches(self, state):
            return True if state["counter"] == 0 else "counter is not 0"

    class Wrong(CounterTask):
        def start_matches(self, state):
            return "counter is not 7"

    space = counter_env(CounterTask()).observation_space
    assert verify_trace(lines, task=Picky, observation_space=space).passed
    report = verify_trace(lines, task=Wrong, observation_space=space)
    assert [check.name for check in report.failed()] == ["start"]


def test_cli(tmp_path, lines):
    good = tmp_path / "good.jsonl"
    good.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    bad = tmp_path / "bad.jsonl"
    broken = tampered(lines, first_step(lambda s: s.update(reward=9.0)))
    bad.write_text("\n".join(json.dumps(line) for line in broken) + "\n")
    session = tmp_path / "run.json"
    session.write_text(json.dumps({"environment": "dummy/counter", "trace": lines}))

    runner = CliRunner()
    result = runner.invoke(app, ["trace", "verify", str(good), str(session), "--frames"])
    assert result.exit_code == 0, result.stdout
    assert "2 episodes" in result.stdout
    result = runner.invoke(app, ["trace", "verify", str(good), str(bad)])
    assert result.exit_code == 1
    assert "replay" in result.stdout
    result = runner.invoke(app, ["trace", "verify", str(bad), "--json"])
    assert json.loads(result.stdout)[0]["ok"] is False
