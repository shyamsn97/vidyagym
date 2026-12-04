"""Offline tests: reset options, start_matches, describe and evaluate on mock transitions."""
from types import SimpleNamespace

from vidyagym import Transition
from vidyagym_cs2.tasks import Aim
from vidyagym_cs2.teacher import Teacher

STATE = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0, "kills": 0, "deaths": 0, "bots_alive": 5, "elapsed_s": 0.1}


def ev(kind):
    return SimpleNamespace(kind=kind)


def test_reset_options_deterministic_and_complete():
    t = Aim()
    a, b = t.reset_options(3), Aim().reset_options(3)
    assert a == b and len(a["bots"]) == 5
    assert a != Aim().reset_options(4)
    assert set(a) == {"map", "player", "bots", "loadout", "infinite_ammo", "no_recoil"}


def test_start_matches():
    t = Aim(); t.reset_options(1)
    assert t.start_matches(STATE)
    assert not t.start_matches({**STATE, "bots_alive": 2})
    assert not t.start_matches({})


def test_describe_follows_state():
    t = Aim(); t.reset_options(1)
    assert t.describe(STATE) != t.describe({**STATE, "yaw": 30.0, "kills": 2})


def test_evaluate_noop_zero_and_kill_pays():
    t = Aim(); t.reset_options(1)
    t.begin(SimpleNamespace(observation={"state": STATE}, info={}))
    priv = {"bots": [{"d_yaw": 20.0, "d_pitch": 1.0}]}
    r0 = t.evaluate(Transition(observation={"state": STATE}, events=(), info={"privileged": priv}))
    r1 = t.evaluate(Transition(observation={"state": STATE}, events=(), info={"privileged": priv}))
    assert r0.reward == 0.0 and r1.reward == 0.0
    closer = {"bots": [{"d_yaw": 5.0, "d_pitch": 1.0}]}
    r2 = t.evaluate(Transition(observation={"state": STATE}, events=(), info={"privileged": closer}))
    assert 0 < r2.reward < 0.2
    r3 = t.evaluate(Transition(observation={"state": STATE}, events=(ev("kill"),), info={"privileged": closer}))
    assert r3.reward >= 1.0


def test_shaping_capped():
    t = Aim(); t.reset_options(1)
    t.begin(SimpleNamespace(observation={"state": STATE}, info={}))
    total = 0.0
    for i in range(200):
        far = {"bots": [{"d_yaw": 40.0, "d_pitch": 0.0}]}
        near = {"bots": [{"d_yaw": 1.0, "d_pitch": 0.0}]}
        for p in (far, near):
            total += t.evaluate(Transition(observation={"state": STATE}, events=(), info={"privileged": p})).reward
    assert total <= t.SHAPING_CAP + 1e-9


def test_teacher_aims_and_fires():
    t = Teacher(); t.reset()
    a = t.act({}, {"privileged": {"bots": [{"d_yaw": 0.2, "d_pitch": 0.1}]}})
    assert a["mouse_left"] == 1
    b = t.act({}, {"privileged": {"bots": [{"d_yaw": 25.0, "d_pitch": 0.0}]}})
    assert b["mouse_left"] == 0 and b["yaw"] != 0.0
