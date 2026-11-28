"""Offline tests of the fight spec, the catalog ids, and the legal moves (no game needed)."""

import numpy as np
import pytest

from vidyagym_sts2 import catalog
from vidyagym_sts2.plugin import MAX_CHOICES, MAX_ENEMIES, MAX_HAND, MAX_POTIONS, MAX_POWERS, OBSERVATION_SPACE
from vidyagym_sts2.tasks import BossFight

KEYS = {"character", "encounter", "act", "deck", "relics", "potions", "potion_slots", "max_hp", "hp",
        "ascension", "seed", "fast_mode"}


def test_spec_is_deterministic_and_varies():
    task = BossFight()
    first, again, other = task.reset_options(3), task.reset_options(3), task.reset_options(4)
    assert first == again
    assert first != other
    assert set(first) == KEYS


def test_default_spec_is_a_boss_fight_with_known_ids():
    task = BossFight()
    for seed in range(30):
        spec = task.reset_options(seed)
        assert spec["encounter"] in catalog.bosses()
        assert spec["act"] == catalog.bosses()[spec["encounter"]]["act"]
        assert spec["character"] in catalog.characters()
        assert 15 <= len(spec["deck"]) <= 25
        for card in spec["deck"]:
            assert card["id"] in catalog.cards()
            assert 0 <= card["upgrades"] <= catalog.cards()[card["id"]]["max_upgrade"]
        assert all(r in catalog.relics() for r in spec["relics"])
        assert len(spec["potions"]) <= spec["potion_slots"]
        assert 1 <= spec["hp"] <= spec["max_hp"]


def test_everything_is_configurable():
    task = BossFight(character="SILENT", boss=["QUEEN_BOSS"], deck=["NEUTRALIZE", {"id": "BACKFLIP", "upgrades": 1}],
                     relics=[], potions=["FIRE_POTION"], max_hp=50, hp_fraction=0.5, ascension=2, fast_mode="fast")
    spec = task.reset_options(0)
    assert spec["character"] == "SILENT" and spec["encounter"] == "QUEEN_BOSS" and spec["act"] == "GLORY"
    assert spec["deck"] == [{"id": "NEUTRALIZE", "upgrades": 0}, {"id": "BACKFLIP", "upgrades": 1}]
    assert spec["relics"] == [] and spec["potions"] == ["FIRE_POTION"]
    assert (spec["max_hp"], spec["hp"], spec["ascension"], spec["fast_mode"]) == (50, 25, 2, "fast")
    acts = BossFight(acts=["HIVE"]).reset_options(1)
    assert catalog.bosses()[acts["encounter"]]["act"] == "HIVE"
    with pytest.raises(ValueError):
        BossFight(character="NOBODY").reset_options(0)


def test_catalog_ids_round_trip():
    for kind in ("cards", "monsters", "powers", "potions", "orbs"):
        some = sorted({e if isinstance(e, str) else e["id"] for e in catalog.data()[kind]})[:5]
        for id_ in some:
            assert catalog.name_of(kind, catalog.index_of(kind, id_)) == id_
    assert catalog.name_of("cards", 0) == ""


def _state(**over):
    state = OBSERVATION_SPACE["state"].sample()
    zeros = {
        "hand": np.zeros((MAX_HAND, 7), np.int32), "enemies": np.zeros((MAX_ENEMIES, 8), np.int32),
        "potions": np.zeros((MAX_POTIONS, 3), np.int32), "choice": np.zeros((MAX_CHOICES, 3), np.int32),
        "player_powers": np.zeros((MAX_POWERS, 2), np.int32),
    }
    state.update(zeros)
    state.update(hand_count=0, enemy_count=0, potion_slots=0, choice_count=0, enemy_hp=100, enemy_max_hp=200,
                 won=0, lost=0, hp=50, max_hp=80, summary="test")
    state.update(over)
    return state


def test_legal_moves_on_the_players_turn():
    strike, defend = catalog.index_of("cards", "STRIKE_IRONCLAD"), catalog.index_of("cards", "DEFEND_IRONCLAD")
    hand = np.zeros((MAX_HAND, 7), np.int32)
    hand[0] = [strike, 1, -1, 0, 1, 2, 1]   # playable, one enemy
    hand[1] = [defend, 1, -1, 0, 1, 1, 2]   # playable, self
    hand[2] = [defend, 1, -1, 0, 0, 1, 2]   # not playable
    enemies = np.zeros((MAX_ENEMIES, 8), np.int32)
    enemies[0] = [1, 10, 10, 0, 1, 1, 5, 1]
    enemies[1] = [1, 10, 10, 0, 0, 1, 5, 1]  # not targetable
    moves = BossFight().legal_actions({"state": _state(phase=1, hand=hand, hand_count=3, enemies=enemies, enemy_count=2)})
    assert set(moves) == {"play_0_at_0", "play_1", "end_turn"}
    assert moves["play_0_at_0"][0] == {"kind": 1, "index": 0, "target": 0}


def test_legal_moves_in_a_card_choice_and_while_waiting():
    choice = np.zeros((MAX_CHOICES, 3), np.int32)
    choice[:3, 0] = 1
    moves = BossFight().legal_actions({"state": _state(phase=3, choice=choice, choice_count=3, choice_min=0,
                                                       choice_max=1, choice_selected=0)})
    assert set(moves) == {"choose_0", "choose_1", "choose_2", "skip"}
    assert set(BossFight().legal_actions({"state": _state(phase=2)})) == {"wait"}
