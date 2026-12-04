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


from vidyagym import ResetResult, Transition
from vidyagym import GameEvent
import inspect


def _state(**kw):
    s = dict(x=-177.0, y=-7.0, z=64.03125, pitch=0.0, yaw=0.0, health=100.0, kills=0, deaths=0,
             bots_alive=4, n_bots=4)
    s.update(kw)
    return s


def _task():
    t = TASKS["aim"]()
    opts = t.reset_options(seed=3)
    priv = {"bots": [{"userid": i, "pos": p, "alive": True} for i, p in enumerate(opts["bots"])]}
    t.begin(ResetResult(observation={"state": _state()}, info={"privileged": priv}))
    return t, opts, priv


def test_reset_options_keys_and_start_matches():
    t, opts, _ = _task()
    assert set(opts) == {"map", "player_spawn", "player_angles", "bots", "respawn_points",
                         "respawn_delay_s", "weapon"}
    assert len(opts["bots"]) == 4 and t.start_matches(_state())
    assert not t.start_matches(_state(n_bots=2))
    assert not t.start_matches(_state(health=0.0))
    assert t.reset_options(seed=3) == opts  # deterministic


def test_describe_follows_state():
    t, _, _ = _task()
    assert t.describe(_state(yaw=10.0)) != t.describe(_state(yaw=20.0))
    assert t.describe(_state(kills=2)) != t.describe(_state())


def test_noop_is_zero_and_kill_pays():
    t, _, priv = _task()
    r = t.evaluate(Transition(observation={"state": _state()}, info={"privileged": priv}))
    assert sum(r.reward_terms.values()) == 0.0
    ev = GameEvent(seq=1, kind="kill", t=0.1)
    if True:
        r = t.evaluate(Transition(observation={"state": _state(kills=1)}, events=(ev,), info={"privileged": priv}))
        assert r.reward_terms["kill"] == 1.0


def test_shaping_bounded_below_a_win():
    t, _, priv = _task()
    tot = 0.0
    for i in range(120):
        yaw = 40.0 if i % 2 else 0.0  # oscillate to farm progress
        r = t.evaluate(Transition(observation={"state": _state(yaw=yaw)}, info={"privileged": priv}))
        tot += r.reward_terms["aim_progress"]
    assert tot <= t.SHAPING_CAP < t.KILL_REWARD
