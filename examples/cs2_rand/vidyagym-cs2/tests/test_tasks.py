"""Offline task tests (no game needed): reset options, start state, description, rewards."""

from pathlib import Path

import pytest

from vidyagym import Transition
from vidyagym.gym.traces import replay
from vidyagym_cs2.plugin import OBSERVATION_SPACE
from vidyagym_cs2.tasks import TASKS, aim_error

TRACES = sorted((Path(__file__).parents[1] / "evidence" / "traces").glob("*.jsonl"))


def state(**kw):
    base = dict(x=0.0, y=0.0, z=0.03, pitch=0.0, yaw=180.0, health=100, ammo=30,
                kills=0, shots=0, hits=0, time=0.0, bots=5)
    base.update(kw)
    return base


def priv(*bots):
    return {"eye": [0.0, 0.0, 64.03], "bots": [{"id": i, "eye": list(b)} for i, b in enumerate(bots)]}


class Init:
    def __init__(self, st, p):
        self.observation = {"state": st}
        self.info = {"privileged": p}


def tr(st, p=None, events=()):
    return Transition(observation={"state": st}, events=tuple(events), info={"privileged": p} if p else {})


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_tasks_construct(task_id):
    task = TASKS[task_id]()
    assert task.id == task_id
    assert task.max_steps is None or task.max_steps > 0


def test_reset_options_describe_the_scene():
    task = TASKS["aim"]()
    opts = task.reset_options(1)
    assert opts["bots"]["count"] == task.n_bots
    assert opts["bots"]["region"]["max_dist"] > opts["bots"]["region"]["min_dist"]
    assert opts["player"]["pos"] == list(task.spawn)
    assert set(opts) == {"rules", "player", "bots"}


def test_start_matches_and_describe():
    task = TASKS["aim"]()
    assert task.start_matches(state()) is True
    assert not task.start_matches(state(bots=2))
    assert not task.start_matches(state(health=0))
    assert not task.start_matches(state(x=900.0))
    assert "Time left" in task.describe(state(time=4.0, kills=2))
    assert task.describe(state(time=4.0)) != task.describe(state(time=5.0))


def test_do_nothing_is_zero_and_kills_pay():
    task = TASKS["aim"]()
    p = priv([-300.0, 0.0, 64.0])
    task.begin(Init(state(), p))
    for t in range(1, 6):
        r = task.evaluate(tr(state(time=t * 0.1), p))
        assert r.reward == 0.0 and not r.terminated
    r = task.evaluate(tr(state(time=1.0, kills=1, bots=4), p))
    assert r.reward_terms["kill"] == 1.0


def test_shaping_is_bounded_below_one_kill():
    task = TASKS["aim"]()
    p = priv([-300.0, 0.0, 64.0])
    task.begin(Init(state(yaw=0.0), p))
    total = 0.0
    for i in range(1, 181):  # sweep the crosshair onto the bot a degree at a time
        r = task.evaluate(tr(state(yaw=0.0 + i, time=i * 0.1), p))
        total += r.reward_terms["aim_progress"]
    assert 0.0 < total < 0.5 + 1e-9


def test_time_limit_terminates():
    task = TASKS["aim"]()
    task.begin(Init(state(), None))
    assert task.evaluate(tr(state(time=task.duration_s + 0.1))).terminated


def test_aim_error_is_zero_on_target():
    err, bot = aim_error(state(pitch=3.43), priv([-300.0, 0.0, 50.03]))
    assert bot == 0 and err < 0.5


@pytest.mark.parametrize("trace", TRACES, ids=[t.name for t in TRACES])
@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_trace_replay_is_stable(task_id, trace):
    first = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    second = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    assert [r.reward for r in first] == [r.reward for r in second]
