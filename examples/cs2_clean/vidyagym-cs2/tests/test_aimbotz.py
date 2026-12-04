"""Offline tests for the aimbotz task on mock transitions."""
import pytest
from vidyagym import GameEvent, ResetResult, Transition

from vidyagym_cs2.tasks import Aimbotz


def state(**kw):
    s = dict(x=0, y=0, z=64, yaw=0, pitch=0, health=100, armor=100, kills=0, deaths=0, headshots=0,
             ammo_clip=30, ammo_reserve=90, has_weapon=1, alive=1, map_loaded=1, playing=1, bots=5)
    s.update(kw)
    return s


def tr(st, *kinds):
    ev = tuple(GameEvent(seq=i + 1, kind=k) for i, k in enumerate(kinds))
    return Transition(observation={"state": st}, events=ev)


def fresh():
    t = Aimbotz()
    t.begin(ResetResult(observation={"state": state()}))
    return t


def test_reset_options_keys():
    o = Aimbotz().reset_options(1)
    assert o["map"] == "aim_botz" and o["num_bots"] == 5 and o["bots_stationary"]


def test_start_matches():
    t = Aimbotz()
    assert t.start_matches(state()) is True
    assert isinstance(t.start_matches(state(map_loaded=0)), str)
    assert isinstance(t.start_matches(state(alive=0)), str)
    assert isinstance(t.start_matches(state(bots=1)), str)


def test_noop_pays_nothing():
    t = fresh()
    assert sum(t.evaluate(tr(state())).reward_terms.values()) == 0.0


def test_kill_rewarded_and_describe_changes():
    t = fresh()
    a = t.describe(state())
    r = t.evaluate(tr(state(kills=1, yaw=3), "shot", "kill"))
    assert r.reward_terms["kill"] == 1.0 and not r.terminated
    assert t.describe(state(kills=1, yaw=3)) != a


def test_shaping_capped_below_win():
    t = fresh()
    total = 0.0
    for _ in range(500):
        total += t.evaluate(tr(state(), "shot")).reward_terms["shots"]
    assert total <= t.shot_shaping_cap < t.kill_reward


def test_success_terminates():
    t = fresh()
    r = t.evaluate(tr(state(kills=5), "kill"))
    assert r.terminated and r.success
