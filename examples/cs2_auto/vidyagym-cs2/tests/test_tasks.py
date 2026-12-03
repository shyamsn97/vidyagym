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


def _obs(**kw):
    s = dict(x=0, y=0, z=64, pitch=0, yaw=0, health=100, armor=0, ammo_clip=150, ammo_reserve=90,
             damage_dealt=0, elapsed_s=0.0, kills=0, deaths=0, round_kills=0, bots=10, alive=1)
    s.update(kw)
    return {"state": s}


def test_options_start_describe_evaluate():
    from vidyagym import ResetResult, Transition

    t = TASKS["aim"]()
    opts = t.reset_options(1)
    assert opts["map"] == "aim_botz" and opts["restart_round"] and opts["min_bots"] > 0
    assert t.start_matches(_obs()["state"]) is True
    assert isinstance(t.start_matches(_obs(bots=0)["state"]), str)
    assert isinstance(t.start_matches(_obs(alive=0, health=0)["state"]), str)
    t.begin(ResetResult(observation=_obs()))
    idle = t.evaluate(Transition(observation=_obs(elapsed_s=1.0)))
    assert sum(idle.reward_terms.values()) == 0 and not idle.terminated
    assert "Kills 0" in t.describe(_obs()["state"])
    hit = t.evaluate(Transition(observation=_obs(damage_dealt=40, elapsed_s=2.0)))
    assert 0 < sum(hit.reward_terms.values()) < 1
    kill = t.evaluate(Transition(observation=_obs(damage_dealt=140, kills=1, elapsed_s=3.0)))
    assert kill.reward_terms["kill"] == 1.0
    end = t.evaluate(Transition(observation=_obs(kills=1, damage_dealt=140, elapsed_s=31.0)))
    assert end.terminated and end.reason == "time_up"
    # shaping stays below one success bonus even with absurd damage
    t.begin(ResetResult(observation=_obs()))
    tot = sum(sum(t.evaluate(Transition(observation=_obs(damage_dealt=1e6 * i))).reward_terms.values()) for i in range(1, 5))
    assert tot <= t.shaping_cap + 1e-9 < t.success_bonus
