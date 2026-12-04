"""Offline task tests: reset options, start_matches, describe, evaluate on mock transitions."""

from types import SimpleNamespace

import pytest

from vidyagym.gym.traces import replay  # noqa: F401
from vidyagym_cs2.tasks import TASKS, Aim
from vidyagym_cs2.teacher import Teacher

GOOD = dict(x=900.0, y=-800.0, z=0.0, yaw=90.0, pitch=0.0, health=100.0, ammo=30.0, kills=0.0, deaths=0.0,
            elapsed=0.0, bots=5.0, map_loaded=1.0, gsi_age_ms=10.0)


def tr(state, events=(), privileged=None):
    return SimpleNamespace(observation={"state": state}, events=tuple(events), info={"privileged": privileged or {}})


def kill():
    return SimpleNamespace(kind="kill")


def test_construct():
    assert TASKS["aim"]().id == "aim"


def test_reset_options_deterministic_and_flat():
    t = Aim()
    a, b = t.reset_options(3), t.reset_options(3)
    assert a == b and a != t.reset_options(4)
    assert all(p[2] == 0.0 for p in a["bots"]["pool"]) and len(a["bots"]["spots"]) == t.bot_count


def test_start_matches():
    t = Aim()
    assert t.start_matches(GOOD) is True
    assert isinstance(t.start_matches({**GOOD, "bots": 2.0}), str)
    assert isinstance(t.start_matches({**GOOD, "map_loaded": 0.0}), str)
    assert isinstance(t.start_matches({**GOOD, "health": 0.0}), str)


def test_describe_follows_state():
    t = Aim()
    assert t.describe(GOOD) != t.describe({**GOOD, "yaw": 10.0, "kills": 2.0, "elapsed": 5.0})


def test_noop_zero_and_kill_reward():
    t = Aim()
    t.begin(SimpleNamespace(observation={"state": GOOD}))
    priv = {"bots": [{"pos": [900.0, -300.0, 0.0], "alive_est": True}]}
    total = sum(t.evaluate(tr(GOOD, privileged=priv)).reward for _ in range(10))
    assert total == 0.0
    assert t.evaluate(tr({**GOOD, "kills": 1.0}, [kill()], priv)).reward == 1.0


def test_shaping_capped_below_win():
    t = Aim()
    t.begin(SimpleNamespace(observation={"state": GOOD}))
    total = 0.0
    for i in range(200):
        s = {**GOOD, "yaw": 110.0 - 0.1 * i}
        total += t.evaluate(tr(s, privileged={"bots": [{"pos": [900.0, -300.0, 0.0], "alive_est": True}]})).reward
    assert 0 < total <= Aim.SHAPING_CAP < Aim.KILL_REWARD


def test_time_up_terminates():
    t = Aim()
    t.begin(SimpleNamespace(observation={"state": GOOD}))
    assert t.evaluate(tr({**GOOD, "elapsed": 46.0})).terminated


def test_teacher_aims_and_fires():
    pos = [800.0, -300.0, 0.0]
    a = Teacher().act({"state": GOOD}, {"privileged": {"bots": [{"pos": pos, "alive_est": True}]}})
    assert a["yaw"] < 0 and a["mouse_left"] == 0  # target is left (+Source yaw): negative = turn left
    on = Teacher().act({"state": {**GOOD, "yaw": 90.0 + __import__("math").degrees(__import__("math").atan2(-300+800-0, 0)) * 0 + 11.3}}, {"privileged": {"bots": [{"pos": pos, "alive_est": True}]}})
    assert on["mouse_left"] == 1
