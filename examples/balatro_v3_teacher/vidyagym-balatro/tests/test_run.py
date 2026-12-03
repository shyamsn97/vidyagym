"""Offline tests of run configuration, seeding, legal actions, reward and the teacher (no game needed)."""

import numpy as np
import pytest

from vidyagym import GameEvent, ResetResult, Transition
from vidyagym_balatro.moves import MOVE_INDEX, MOVES, move
from vidyagym_balatro.plugin import ACTION_SPACE, NOOP_ACTION, OBSERVATION_SPACE
from vidyagym_balatro.tasks import (
    PHASE_BLIND, PHASE_BUSY, PHASE_HAND, PHASE_LOST, PHASE_ROUND_EVAL, PHASE_SHOP, FullRun,
)
from vidyagym_balatro.teacher import Teacher, classify


def test_default_is_a_standard_run():
    run = FullRun().make_run(0)
    assert (run.deck, run.stake, run.ante, run.win_ante) == ("b_red", 1, 1, 8)
    assert run.jokers == [] and run.modifiers == {} and len(run.seed) == 8
    assert run.game_speed == 4.0 and run.unlock_all is True


def test_reset_options_are_the_whole_run():
    options = FullRun().reset_options(7)
    assert set(options) == {"seed", "deck", "stake", "jokers", "consumables", "vouchers", "tags", "modifiers",
                            "rules", "banned", "deck_cards", "deck_filter", "ante", "win_ante", "bosses",
                            "hand_levels", "game_speed", "unlock_all"}


def test_seeded_and_deterministic():
    assert FullRun().make_run(5) == FullRun().make_run(5)
    assert FullRun().make_run(5).seed != FullRun().make_run(6).seed
    assert FullRun(seed="abc").make_run(5).seed == "ABC"


def test_configuration_resolves_names():
    task = FullRun(deck="Black Deck", stake="gold", jokers=["blueprint", {"key": "j_joker", "edition": "foil"}],
                   consumables=["jupiter"], vouchers=["v_grabber"], tags=["tag_negative"], dollars=(10, 20),
                   bosses={8: ["bl_final_heart", "bl_final_bell"]}, deck_cards=["AS", "10H", {"rank": "K", "suit": "D", "seal": "red"}],
                   rules=["no_interest", {"id": "discard_cost", "value": 1}], hand_levels={"Flush": 2},
                   random_jokers=2, random_vouchers=1)
    run = task.make_run(3)
    assert run.deck == "b_black" and run.stake == 8
    assert [j["key"] for j in run.jokers][:2] == ["j_blueprint", "j_joker"] and len(run.jokers) == 4
    assert 10 <= run.modifiers["dollars"] <= 20 and len(run.vouchers) == 2
    assert run.bosses["8"] in ("bl_final_heart", "bl_final_bell")
    assert run.deck_cards[1] == {"s": "H", "r": "T", "e": None, "d": None, "g": None}
    assert run.deck_cards[2]["g"] == "Red"


@pytest.mark.parametrize("bad", [{"deck": "b_nope"}, {"stake": 9}, {"jokers": ["j_nope"]}, {"rules": ["nope"]},
                                 {"seed": "O0O"}, {"hand_levels": {"Nope": 1}}, {"deck_cards": ["ZZ"]}])
def test_bad_configuration_is_rejected(bad):
    with pytest.raises((ValueError, KeyError)):
        FullRun(**bad)


def test_move_table():
    assert len(MOVES) == len(set(MOVES)) == ACTION_SPACE["move"].n == 113
    assert NOOP_ACTION == move("noop") == {"move": 0}
    assert MOVE_INDEX["toggle_0"] == 10 and MOVES[-1] == "pick_7"


def _state(phase, hand=(), **extra):
    state = {}
    for key, space in OBSERVATION_SPACE["state"].spaces.items():
        if key == "summary":
            state[key] = "Phase: test."
        elif getattr(space, "shape", None):
            state[key] = np.zeros(space.shape, dtype=space.dtype)
        else:
            state[key] = 0.0 if getattr(space, "dtype", np.dtype(int)).kind == "f" else 0
    state["poker_hands"][:] = [[1, c, m, 0] for c, m in
                               [(160, 16), (140, 14), (120, 12), (100, 8), (60, 7), (40, 4), (35, 4), (30, 4),
                                (30, 3), (20, 2), (10, 2), (5, 1)]]
    state.update({"phase": phase, "hand_count": len(hand), "discards_left": 3, "hands_left": 4, **extra})
    for i, (rank, suit) in enumerate(hand):
        state["hand"][i][:4] = [1, 1, rank, suit]
    return state


HAND = [(14, 1), (14, 2), (9, 3), (7, 1), (5, 4), (4, 2), (12, 3), (2, 1)]  # best: a pair of aces


def test_legal_actions_in_hand_and_shop():
    task = FullRun()
    state = _state(PHASE_HAND, HAND)
    moves = task.legal_actions({"state": state})
    assert sorted(k for k in moves if k.startswith("toggle_")) == sorted(f"toggle_{t}" for t in range(8))
    assert "play" not in moves and all(moves[k][0] in ACTION_SPACE for k in moves)
    state["hand"][2][14] = 1
    moves = task.legal_actions({"state": state})
    assert moves["toggle_2"][1].startswith("deselect") and "play" in moves and "discard" in moves
    assert moves["play"][0] == move("play")
    shop = task.legal_actions({"state": _state(PHASE_SHOP)})
    assert "end_shop" in shop and len(shop) < 40


def test_start_matches_rejects_unready_states():
    task = FullRun(dollars=12, jokers=["j_joker"])
    task.reset_options(0)
    ready = _state(PHASE_BLIND, ante=1, win_ante=8, stake=1, dollars=12, joker_count=1, deck_count=52)
    assert task.start_matches(ready) is True
    menu = dict(ready, phase=PHASE_BUSY, joker_count=0, deck_count=0)
    verdict = task.start_matches(menu)
    assert isinstance(verdict, str) and "phase" in verdict and "joker_count" in verdict


def _begin(task):
    task.reset_options(0)
    start = _state(PHASE_BLIND, ante=1, win_ante=8, stake=1, deck_count=52)
    task.begin(ResetResult(observation={"state": start}))
    return start


def _step(task, state, *kinds):
    events = tuple(GameEvent(seq=i, kind=k) for i, k in enumerate(kinds))
    return task.evaluate(Transition(observation={"state": state}, events=events))


def test_reward_terms():
    task = FullRun()
    start = _begin(task)
    assert sum(_step(task, start).reward_terms.values()) == 0.0  # nothing happens, nothing earned
    playing = _state(PHASE_HAND, HAND, ante=1, win_ante=8, round=1, chips=150, blind_chips=300)
    assert _step(task, playing).reward_terms["score"] == pytest.approx(0.25)
    assert _step(task, playing).reward_terms["score"] == 0.0  # no new progress, no shaping
    won = _state(PHASE_ROUND_EVAL, ante=1, win_ante=8, round=1)
    result = _step(task, won, "blind_defeated")
    assert result.reward_terms["blind"] == 1.0 and not result.terminated
    lost = _state(PHASE_LOST, ante=1, win_ante=8, round=2, lost=1)
    result = _step(task, lost, "game_over")
    assert result.terminated and result.reason == "lost" and result.reward_terms["loss"] == -1.0


def test_describe_follows_state():
    task = FullRun()
    _begin(task)
    a = task.describe(_state(PHASE_HAND, HAND, ante=1, win_ante=8, chips=10, blind_chips=300))
    b = task.describe(_state(PHASE_SHOP, ante=2, win_ante=8, dollars=9))
    assert "Red Deck" in a and "toggle" in a and a != b


@pytest.mark.parametrize("cards, name", [
    ([(14, 1), (14, 2)], "Pair"), ([(2, 1), (3, 1), (4, 1), (5, 1), (14, 1)], "Straight Flush"),
    ([(9, 1), (9, 2), (9, 3), (4, 1), (4, 2)], "Full House"), ([(13, 3)], "High Card"),
    ([(10, 1), (10, 2), (6, 3), (6, 4)], "Two Pair"),
])
def test_classify(cards, name):
    assert classify(cards)[0] == name


def test_teacher_selects_then_plays_the_best_hand():
    teacher = Teacher()
    task = FullRun()
    state = _state(PHASE_HAND, HAND, chips=0, blind_chips=50)  # a pair of aces beats 50
    moves = []
    for _ in range(8):
        legal = task.legal_actions({"state": state})
        action = teacher.act({"state": state}, {"legal_actions": legal})
        name = MOVES[action["move"]]
        assert name in legal
        moves.append(name)
        if not name.startswith("toggle_"):
            break
        t = int(name.split("_")[1])
        state["hand"][t][14] = 1 - state["hand"][t][14]
    assert moves[-1] == "play"
    picked = {t for t in range(8) if state["hand"][t][14]}
    assert {0, 1} <= picked and len(picked) == 5  # both aces, padded to 5 with the lowest cards


def test_teacher_discards_when_far_behind_and_is_deterministic():
    state = _state(PHASE_HAND, HAND, chips=0, blind_chips=10_000, hands_left=2)
    first = Teacher().choose(state)
    assert first == Teacher().choose(state) and first.startswith("toggle_")
    target = Teacher()._discards([(r, s, False) for r, s in HAND], [0, 1])
    assert 0 not in target and 1 not in target and len(target) == 5


@pytest.mark.parametrize("phase, expected", [(PHASE_BLIND, "select_blind"), (PHASE_ROUND_EVAL, "cash_out"),
                                             (PHASE_SHOP, "end_shop"), (PHASE_BUSY, "noop")])
def test_teacher_phases(phase, expected):
    assert Teacher().choose(_state(phase)) == expected
