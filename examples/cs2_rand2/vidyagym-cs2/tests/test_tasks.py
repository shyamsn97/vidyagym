"""Offline task tests: replay recorded traces (no game needed)."""

from pathlib import Path

import pytest

from vidyagym.gym.traces import replay
from vidyagym_cs2.plugin import OBSERVATION_SPACE
from vidyagym_cs2.tasks import TASKS

TRACES = sorted((Path(__file__).parents[1] / "evidence" / "traces").glob("*.jsonl"))


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_tasks_construct(task_id):
    task = TASKS[task_id]()
    assert task.id == task_id
    assert task.max_steps is None or task.max_steps > 0


@pytest.mark.parametrize("trace", TRACES, ids=[t.name for t in TRACES])
@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_trace_replay_is_stable(task_id, trace):
    first = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    second = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    assert [r.reward for r in first] == [r.reward for r in second]


from vidyagym import ResetResult, Transition  # noqa: E402

GOOD = {"x": 0, "y": 0, "z": 64.0, "pitch": 0, "yaw": 0, "kills": 0, "deaths": 0, "elapsed_s": 0.1,
        "time_left_s": 30.0, "bots_alive": 6, "player_alive": 1.0}


def _task():
    t = TASKS["aimbotz"]()
    t.begin(ResetResult(observation={"state": dict(GOOD)}))
    return t


def test_reset_options_describe_region():
    o = TASKS["aimbotz"]().reset_options(1)
    assert o["bots"]["count"] == 6 and o["bots"]["region"]["dist_max"] > o["bots"]["region"]["dist_min"]
    assert o["episode_s"] == 30.0 and o["respawn"]["enabled"]


def test_start_matches():
    t = TASKS["aimbotz"]()
    assert t.start_matches(GOOD)
    assert not t.start_matches({**GOOD, "z": 0.0})
    assert not t.start_matches({**GOOD, "bots_alive": 2})
    assert not t.start_matches({**GOOD, "player_alive": 0.0})


def test_noop_is_zero_and_kill_pays():
    t = _task()
    r = t.evaluate(Transition(observation={"state": dict(GOOD, elapsed_s=1.0, time_left_s=29.0)}))
    assert sum(r.reward_terms.values()) == 0.0 and not r.terminated
    r = t.evaluate(Transition(observation={"state": dict(GOOD, kills=1, time_left_s=28.0)}))
    assert r.reward_terms["kill"] == 1.0


def test_shaping_capped_and_time_up():
    t = _task()
    tot, yaw = 0.0, 90.0
    for i in range(200):
        yaw = 90.0 if i % 2 == 0 else 0.0  # oscillate: gains every other step
        r = t.evaluate(Transition(observation={"state": dict(GOOD, yaw=yaw)}))
        tot += r.reward_terms["aim_progress"]
    assert tot <= t.SHAPING_CAP + 1e-9 < 1.0
    r = t.evaluate(Transition(observation={"state": dict(GOOD, time_left_s=0.0)}))
    assert r.terminated and r.reason == "time_up"
    assert "yaw" in t.describe(GOOD) and "Kills" in t.describe(GOOD)
