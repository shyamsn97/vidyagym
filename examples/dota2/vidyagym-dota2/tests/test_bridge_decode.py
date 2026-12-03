"""Offline checks of the host bridge's decoding against the declared spaces (no game needed)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vidyagym_dota2.plugin import ACTION_SPACE, NOOP_ACTION, OBSERVATION_SPACE
from vidyagym_dota2.tasks import ATTACK0, CAST0, TASKS

SERVER = Path(__file__).parents[1] / "bridge" / "server.py"
spec = importlib.util.spec_from_file_location("dota2_bridge_server", SERVER)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

# What addon_game_mode.lua prints for one observation (body of the VGS lines, joined).
BODY = (
    "seq=4|t=31.50|phase=10|started=1"
    "|hero=1,-1850,-1650,45.00,560,620,250,291,2,700,1,0,0,0,0,3,40,305"
    "|abilities=1,1,1,0,0,4.50,0,0"
    "|enemy=1,1,-900,-800,500,620,200,291,2,0,0,2,1"
    "|units=2,1,300,250,550,550,1;2,2,400,300,300,300,1;1,1,-100,50,200,550,1;2,5,1500,1400,1800,1800,1"
    "|towers=1800,1800,1750,1800"
    "|events=1:last_hit:120:npc_dota_creep_badguys_melee;2:deny:40:npc_dota_creep_goodguys_melee"
)


def decoded(body=BODY):
    state, seq, events, started = server.decode_state(body)
    return state, seq, events, started


def as_observation(state):
    return {"state": {k: (np.asarray(v, dtype=np.float32) if isinstance(v, list) else v) for k, v in state.items()}}


def test_decoded_state_fits_space():
    state, seq, events, started = decoded()
    assert seq == 4 and started
    space = OBSERVATION_SPACE["state"]
    assert set(state) == set(space.spaces)
    for key, sub in space.spaces.items():
        value = np.asarray(state[key], dtype=sub.dtype) if hasattr(sub, "shape") and sub.shape else state[key]
        assert sub.contains(value if not isinstance(value, float) else np.float32(value)), key
    assert [e["kind"] for e in events] == ["last_hit", "deny"]
    assert [e["seq"] for e in events] == [1, 2]


def test_empty_reply_still_fits():
    state, seq, _, started = decoded("seq=-1|t=0|phase=2|started=0|towers=0,1,0,1|events=")
    assert seq is None and not started
    assert state["unit_count"] == 0 and len(state["units"]) == 16


def test_task_reads_the_decoded_state():
    task = TASKS["sf_mid_1v1"]()
    options = task.reset_options(seed=3)
    assert options == TASKS["sf_mid_1v1"]().reset_options(seed=3)
    assert options["spawn"] != TASKS["sf_mid_1v1"]().reset_options(seed=4)["spawn"]
    assert set(options) == server.OPTION_KEYS
    state, *_ = decoded()
    obs = as_observation(state)
    task.begin(SimpleNamespace(observation=obs))
    text = task.describe(obs["state"])
    assert "level 2" in text and len(text) < 4096
    legal = task.legal_actions(obs)
    assert legal["noop"][0] == NOOP_ACTION
    assert f"attack_{3}" in legal and legal["attack_0"][0] == {"order": ATTACK0}
    assert "cast_1" in legal and "cast_2" not in legal and "cast_4" not in legal  # cooldown, level 0
    assert all(ACTION_SPACE.contains(action) for action, _ in legal.values())
    assert legal["cast_1"][0] == {"order": CAST0}

    later = dict(state, last_hits=2, enemy_hp=400.0, enemy_tower_hp=1700.0)
    result = task.evaluate(SimpleNamespace(observation=as_observation(later), events=[]))
    assert result.reward_terms["last_hits"] == 0.25
    assert result.reward_terms["harass"] > 0 and result.reward_terms["enemy_tower"] > 0
    assert not result.terminated


def test_two_kills_win_and_two_deaths_lose():
    state, *_ = decoded()
    for change, reason in (({"kills": 2.0}, "success"), ({"deaths": 2.0}, "failure")):
        task = TASKS["sf_mid_1v1"]()
        task.reset_options(seed=0)
        task.begin(SimpleNamespace(observation=as_observation(state)))
        result = task.evaluate(SimpleNamespace(observation=as_observation(dict(state, **change)), events=[]))
        assert result.terminated and result.reason == reason


def test_missing_tower_does_not_end_the_match():
    state, *_ = decoded()
    gone = dict(state, tower_hp=0.0, tower_max_hp=1.0, enemy_tower_hp=0.0, enemy_tower_max_hp=1.0)
    task = TASKS["sf_mid_1v1"]()
    task.reset_options(seed=0)
    task.begin(SimpleNamespace(observation=as_observation(gone)))
    result = task.evaluate(SimpleNamespace(observation=as_observation(gone), events=[]))
    assert not result.terminated
