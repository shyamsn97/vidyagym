"""Offline tests of the aim task on mock transitions (no game)."""

import math

from vidyagym import ResetResult, Transition
from vidyagym.schemas.models import GameEvent

from vidyagym_cs2.tasks import Aim


def state(task, yaw=0.0, kills=0, **kw):
    p = task.player_pos
    s = dict(x=p[0], y=p[1], z=p[2], yaw=yaw, pitch=0.0,
             fwd_x=math.cos(math.radians(yaw)), fwd_y=math.sin(math.radians(yaw)), fwd_z=0.0,
             health=100.0, alive=1, ammo_clip=30, ammo_reserve=90, kills=kills, deaths=0,
             headshots=0.0, armor=100.0, elapsed_s=1.0, bots=task.n_bots, live=1, round_live=1)
    s.update(kw)
    return s


def started(seed=1):
    t = Aim()
    opts = t.reset_options(seed)
    s = state(t)
    t.begin(ResetResult(observation={"state": s}))
    return t, opts, s


def step(t, s, *events):
    ev = tuple(GameEvent(seq=i, kind=k) for i, k in enumerate(events))
    return t.evaluate(Transition(observation={"state": s}, events=ev))


def test_reset_options_are_deterministic_and_complete():
    t, opts, _ = started(5)
    assert opts == Aim().reset_options(5)
    assert opts != Aim().reset_options(6)
    assert opts["map"] == "aim_botz" and len(opts["bots"]["positions"]) == t.n_bots
    assert opts["player"]["pos"] == list(t.player_pos)
    # bots stand in front of the start view
    for bx, by, _ in opts["bots"]["positions"]:
        ang = math.degrees(math.atan2(by - t.player_pos[1], bx - t.player_pos[0]))
        assert t.min_arc_deg - 4 <= abs(ang) <= t.arc_deg + 4


def test_start_matches():
    t, _, s = started()
    assert t.start_matches(s) is True
    assert isinstance(t.start_matches({**s, "alive": 0}), str)
    assert isinstance(t.start_matches({**s, "bots": 0}), str)
    assert isinstance(t.start_matches({**s, "x": s["x"] + 500}), str)
    assert isinstance(t.start_matches({**s, "live": 0}), str)


def test_describe_changes_with_state():
    t, _, s = started()
    a = t.describe(s)
    b = t.describe({**s, "yaw": 10.0, "kills": 2, "elapsed_s": 5.0, "ammo_clip": 20})
    assert a != b and "Kills 2" in b


def test_kill_reward_and_success():
    t, _, s = started()
    r = step(t, s, "kill")
    assert r.reward_terms["kill"] == 1.0 and not r.terminated
    for _ in range(t.goal_kills - 1):
        r = step(t, s, "kill")
    assert r.success and r.terminated and r.reward_terms["success"] > 0


def test_shaping_is_positive_when_aimed_and_capped_below_a_win():
    t, _, s = started()
    total = 0.0
    # aim straight at the first slot
    sx, sy, sz = t.slots[0]
    yaw = math.degrees(math.atan2(sy - s["y"], sx - s["x"]))
    aimed = state(t, yaw=yaw)
    for _ in range(t.max_steps * 5):
        r = step(t, aimed)
        total += r.reward
    assert 0 < total <= t.AIM_CAP + 1e-9
    assert total < t.goal_kills  # a failed episode never out-earns a win


def test_noop_earns_zero():
    t, _, s = started()
    total = sum(step(t, s).reward for _ in range(t.max_steps))
    assert total == 0.0
