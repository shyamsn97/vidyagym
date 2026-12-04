"""Offline task tests on mock transitions (no game needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

from vidyagym_ror2.tasks import TASKS, Survive
from vidyagym_ror2.teacher import Teacher

BASE = dict(x=0, y=0, z=0, yaw=0, pitch=0, health=100, max_health=110, alive=1, enemies=4,
            kills=0, nearest_enemy=15, damage_dealt=0, run_time=0)


def tr(events=(), **st):
    s = {**BASE, **st}
    return SimpleNamespace(observation={"state": s}, events=[SimpleNamespace(kind=k, payload=p) for k, p in events])


def test_construct():
    assert TASKS["survive"]().id == "survive"


def test_reset_options_keys_known():
    opts = Survive().reset_options(1)
    assert set(opts) <= {"stage", "survivor", "difficulty", "enemies", "items", "equipment", "spawn",
                         "spawn_yaw", "director", "money", "clear_enemies", "speed", "settle_s"}


def test_start_matches():
    t = Survive()
    assert t.start_matches(BASE)
    assert not t.start_matches({**BASE, "enemies": 0})
    assert not t.start_matches({**BASE, "alive": 0})


def test_noop_zero_reward():
    t = Survive()
    r = t.evaluate(tr())
    assert sum(r.reward_terms.values()) == 0 and not r.terminated


def test_win_beats_failure_and_shaping_capped():
    t = Survive()
    total = 0.0
    for _ in range(50):
        r = t.evaluate(tr([("damage", {"amount": 5000})]))
        total += sum(r.reward_terms.values())
    assert total <= t.shaping_cap + 1e-6
    t = Survive()
    win = 0.0
    for _ in range(3):
        win += sum(t.evaluate(tr([("kill", {})], enemies=1)).reward_terms.values())
    r = t.evaluate(tr([("kill", {})], enemies=0))
    win += sum(r.reward_terms.values())
    assert r.success and r.terminated
    t2 = Survive()
    fail = sum(t2.evaluate(tr([("kill", {})] * 3 + [("damage", {"amount": 5000}), ("death", {})], alive=0)).reward_terms.values())
    assert win > fail


def test_describe_changes():
    t = Survive()
    assert t.describe(BASE) != t.describe({**BASE, "x": 50, "yaw": 90})


def test_teacher_aims_and_fires():
    info = {"privileged": {"enemies": [{"dist": 15, "yaw_err": 20, "pitch_err": -3, "los": True}]}}
    a = Teacher().act(None, info)
    assert a["yaw"] > 0 and a["pitch"] < 0
    info["privileged"]["enemies"][0]["yaw_err"] = 2
    assert Teacher().act(None, info)["mouse_left"] == 1
