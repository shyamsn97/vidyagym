"""Offline tests of the aimbotz task on mock transitions."""

from vidyagym import ResetResult, Transition
from vidyagym_cs2.plugin import STATE_KEYS
from vidyagym_cs2.tasks import Aimbotz


def state(**kw):
    base = {k: 0.0 for k in STATE_KEYS} | {"health": 100.0, "alive": 1.0, "map_loaded": 1.0,
                                           "bots_present": 8.0, "bots_alive": 8.0, "ammo_clip": 30.0}
    return base | kw


def priv(err):
    return {"privileged": {"bots": [{"alive": True, "d_yaw": err, "d_pitch": 0.0}]}}


def started(task):
    task.begin(ResetResult(observation={"state": state()}, info=priv(20.0)))


def tr(st, info):
    return Transition(observation={"state": st}, info=info)


def test_reset_options_deterministic_and_complete():
    t = Aimbotz()
    a, b = t.reset_options(3), t.reset_options(3)
    assert a == b and a != t.reset_options(4)
    assert len(a["bots"]["positions"]) == a["bots"]["count"] == 8
    assert {"map", "cvars", "player", "loadout", "bots"} <= set(a)


def test_start_matches():
    t = Aimbotz()
    assert t.start_matches(state())
    assert not t.start_matches(state(bots_present=2.0))
    assert not t.start_matches(state(map_loaded=0.0))
    assert not t.start_matches(state(alive=0.0, health=0.0))


def test_describe_follows_state():
    t = Aimbotz()
    assert t.describe(state(yaw=5.0)) != t.describe(state(yaw=9.0))
    assert t.describe(state(kills=1.0)) != t.describe(state(kills=2.0))


def test_do_nothing_zero_and_kill_reward_and_cap():
    t = Aimbotz()
    started(t)
    assert sum(t.evaluate(tr(state(), priv(20.0))).reward_terms.values()) == 0.0
    r = t.evaluate(tr(state(kills=1.0), priv(20.0)))
    assert r.reward_terms["kill"] == 1.0
    total = 0.0
    err = 20.0
    for _ in range(5000):  # ratcheting can never exceed the cap
        err = max(0.01, err - 0.5)
        total += t.evaluate(tr(state(kills=1.0), priv(err))).reward_terms["aim_progress"]
    assert total <= t.shaping_cap + 1e-9
    assert t.shaping_cap < t.success_kills * t.kill_reward
