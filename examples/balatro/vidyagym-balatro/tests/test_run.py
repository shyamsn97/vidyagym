"""Offline tests of run configuration, seeding and legal actions (no game needed)."""

import numpy as np
import pytest

from vidyagym_balatro.plugin import ACTION_SPACE, OBSERVATION_SPACE
from vidyagym_balatro.tasks import FullRun, PHASE_HAND, PHASE_SHOP


def test_default_is_a_standard_run():
    run = FullRun().make_run(0)
    assert (run.deck, run.stake, run.ante, run.win_ante) == ("b_red", 1, 1, 8)
    assert run.jokers == [] and run.modifiers == {} and len(run.seed) == 8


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


def _observation(phase, hand_count=0, **extra):
    state = OBSERVATION_SPACE["state"].sample()
    for key, space in OBSERVATION_SPACE["state"].spaces.items():
        if hasattr(space, "shape") and space.shape:
            state[key] = np.zeros(space.shape, dtype=space.dtype)
        elif key != "summary":
            state[key] = 0 if not hasattr(space, "dtype") or space.dtype.kind != "f" else 0.0
    state.update(phase=phase, hand_count=hand_count, discards_left=3, **extra)
    for i in range(hand_count):
        state["hand"][i][:4] = [1, 1, 2 + i, 1 + i % 4]
    return {"state": state}


def test_legal_actions_in_hand_and_shop():
    task = FullRun()
    moves = task.legal_actions(_observation(PHASE_HAND, hand_count=8))
    plays = [k for k in moves if k.startswith("play_")]
    assert len(plays) == 218 and all(moves[k][0] in ACTION_SPACE for k in moves)
    shop = task.legal_actions(_observation(PHASE_SHOP))
    assert "end_shop" in shop
