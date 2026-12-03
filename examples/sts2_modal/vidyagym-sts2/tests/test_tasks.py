"""Offline task tests: replay recorded traces (no game needed)."""

from pathlib import Path

import pytest

from vidyagym.gym.traces import replay
from vidyagym_sts2.plugin import OBSERVATION_SPACE
from vidyagym_sts2.tasks import TASKS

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


# ---------------------------------------------------------------- boss task (mock transitions)
from types import SimpleNamespace

from vidyagym import ResetResult, Transition
from vidyagym_sts2.tasks import Boss


def _state(**kw):
    s = {
        "phase": 1, "round": 1, "hp": 80, "max_hp": 80, "block": 0, "energy": 3, "max_energy": 3,
        "draw_count": 5, "discard_count": 0, "exhaust_count": 0, "hand_count": 5, "enemy_count": 1,
        "enemy_hp": 100, "enemy_max_hp": 100, "won": 0, "lost": 0, "summary": "Hand: strike",
        "hand": [[1, 1, -1, 0, 1, 2, 1]] + [[0] * 7] * 9,
        "enemies": [[5, 100, 100, 0, 1, 1, 10, 1]] + [[0] * 8] * 5,
        "potions": [[0, 0, 0]] * 5, "choice": [[0] * 3] * 40, "choice_count": 0, "choice_min": 0,
        "choice_max": 0, "choice_selected": 0,
    }
    s.update(kw)
    return s


def _tr(state, *kinds):
    return Transition(observation={"state": state}, events=tuple(SimpleNamespace(kind=k) for k in kinds))


def test_reset_options_deterministic_and_configurable():
    a, b = Boss(), Boss()
    assert a.reset_options(3) == b.reset_options(3)
    assert any(Boss().reset_options(s)["encounter"] != a.reset_options(3)["encounter"] for s in range(10))
    o = Boss(boss="QUEEN_BOSS", character="SILENT", extra_cards=4, upgrade_prob=1.0, hp=50,
             ascension=3, random_potions=2, extra_relics=1).reset_options(1)
    assert o["encounter"] == "QUEEN_BOSS" and o["act"] == "GLORY" and o["character"] == "SILENT"
    assert len(o["deck"]) == 12 + 4 and o["hp"] == o["max_hp"] == 50 and o["ascension"] == 3
    assert len(o["potions"]) == 2 and len(o["relics"]) == 2
    d = Boss(deck=["BASH", {"id": "BASH", "upgrades": 1}]).reset_options(0)["deck"]
    assert d == [{"id": "BASH", "upgrades": 0}, {"id": "BASH", "upgrades": 1}]


def test_start_matches_and_describe():
    t = Boss()
    t.reset_options(0)
    assert t.start_matches(_state()) is True
    assert isinstance(t.start_matches(_state(phase=0)), str)
    assert t.describe(_state(hp=70)) != t.describe(_state(hp=71))


def test_legal_actions():
    t = Boss()
    moves = t.legal_actions({"state": _state()})
    assert "play0@0" in moves and "end_turn" in moves


def test_reward_shaping_below_win():
    t = Boss()
    t.reset_options(0)
    t.begin(ResetResult(observation={"state": _state()}))
    total = 0.0
    for hp in (80, 40, 0):
        r = t.evaluate(_tr(_state(enemy_hp=1, hp=hp)))
        total += sum(r.reward_terms.values())
    lose = t.evaluate(_tr(_state(enemy_hp=1, hp=0, phase=5, lost=1), "combat_lost"))
    assert lose.terminated and not lose.success
    assert total + sum(lose.reward_terms.values()) < 5.0
    t.begin(ResetResult(observation={"state": _state()}))
    win = t.evaluate(_tr(_state(enemy_hp=0, phase=4, won=1), "combat_won"))
    assert win.success and sum(win.reward_terms.values()) > 9
