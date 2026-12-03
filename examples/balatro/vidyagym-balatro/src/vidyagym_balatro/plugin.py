"""Spaces and plugin for the Balatro full-run environment."""

import string
from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym.package.plugin import plugin_from_manifest

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Layout limits; the bridge (bridge/mod/vidyagym_bridge.lua) sends rows of exactly these sizes.
MAX_HAND, MAX_JOKERS, MAX_CONSUMABLES = 24, 16, 8
MAX_SHOP, MAX_VOUCHERS, MAX_BOOSTERS, MAX_PACK, MAX_DECK, MAX_TAGS = 8, 4, 4, 8, 128, 16
ROW = 16
N_HANDS = 12
BIG = 10**9


class _Summary(gym.spaces.Text):
    """Printable text; a stable repr keeps the generated docs reproducible."""

    def __repr__(self) -> str:
        return f"Text(<= {self.max_length} printable characters)"


def _n(high: int) -> gym.spaces.Discrete:
    return gym.spaces.Discrete(high + 1)


def _cards(n: int) -> gym.spaces.Box:
    return gym.spaces.Box(0, BIG, shape=(n, ROW), dtype=np.int64)


# "pixels" is the game window (captured by VidyaGym); "state" is what the bridge reads from the run.
# phase: 0 busy/animating, 1 choose a blind, 2 play a hand, 3 round won (cash out), 4 shop,
#        5 booster pack open, 6 run lost, 7 run won.
# Card rows (hand, jokers, consumables, shop, vouchers, boosters, pack, deck), one per slot, zeros
# when empty: [kind (1 playing card, 2 joker, 3 tarot, 4 planet, 5 spectral, 6 voucher, 7 booster),
#   center id (catalog.py; for playing cards the enhancement, c_base when none), rank (2-14),
#   suit (1 spades, 2 hearts, 3 clubs, 4 diamonds), edition (1 foil, 2 holo, 3 polychrome,
#   4 negative), seal (1 gold, 2 red, 3 blue, 4 purple), buy cost, sell value, eternal,
#   perishable, perishable rounds left, rental, debuffed, face down, selected,
#   usable (jokers: sellable; consumables: usable now; shop: affordable and room; pack: pickable)]
# deck: the cards left in the draw pile (order is not the draw order).
# poker_hands: [level, chips, mult, times played] per hand, in catalog.hands() order
#   (Flush Five ... High Card).
# blind / boss / small_tag / big_tag / tags: catalog ids of the current blind, this ante's boss,
#   the skip tags on offer, and the tags held. blind_on_deck: 1 small, 2 big, 3 boss.
# pack_kind: 1 arcana, 2 celestial, 3 spectral, 4 standard, 5 buffoon.
# summary: the same in words, with every joker's and consumable's current effect text.
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "pixels": gym.spaces.Box(0, 255, shape=(144, 256, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {
                "phase": gym.spaces.Discrete(8),
                "ante": _n(999),
                "round": _n(9999),
                "win_ante": _n(999),
                "stake": _n(8),
                "dollars": gym.spaces.Box(-BIG, BIG, shape=(), dtype=np.int64),
                "hands_left": _n(999),
                "discards_left": _n(999),
                "hand_size": _n(999),
                "joker_slots": _n(999),
                "consumable_slots": _n(999),
                "chips": gym.spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
                "blind_chips": gym.spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
                "blind_on_deck": _n(3),
                "blind": _n(64),
                "boss": _n(64),
                "small_tag": _n(64),
                "big_tag": _n(64),
                "reroll_cost": _n(BIG),
                "can_reroll_boss": gym.spaces.Discrete(2),
                "deck_count": _n(9999),
                "discard_count": _n(9999),
                "pack_kind": _n(5),
                "pack_choices": _n(9),
                "hands_played": _n(BIG),
                "won": gym.spaces.Discrete(2),
                "lost": gym.spaces.Discrete(2),
                "last_action_ok": gym.spaces.Discrete(2),
                "hand": _cards(MAX_HAND),
                "hand_count": _n(MAX_HAND),
                "jokers": _cards(MAX_JOKERS),
                "joker_count": _n(MAX_JOKERS),
                "consumables": _cards(MAX_CONSUMABLES),
                "consumable_count": _n(MAX_CONSUMABLES),
                "shop": _cards(MAX_SHOP),
                "shop_count": _n(MAX_SHOP),
                "vouchers": _cards(MAX_VOUCHERS),
                "voucher_count": _n(MAX_VOUCHERS),
                "boosters": _cards(MAX_BOOSTERS),
                "booster_count": _n(MAX_BOOSTERS),
                "pack": _cards(MAX_PACK),
                "pack_count": _n(MAX_PACK),
                "deck": _cards(MAX_DECK),
                "tags": gym.spaces.Box(0, 64, shape=(MAX_TAGS,), dtype=np.int64),
                "tag_count": _n(MAX_TAGS),
                "poker_hands": gym.spaces.Box(0, 10**15, shape=(N_HANDS, 4), dtype=np.int64),
                "summary": _Summary(max_length=8192, min_length=0, charset=string.printable),
            }
        ),
    }
)

# One decision per step, through the game's own buttons. `index` is the slot the action is about
# (joker, consumable, shop card, voucher, booster or pack card, counted from 0 at the left);
# `target` is the destination slot for move_joker / move_hand and the hand card for toggle;
# `cards` marks the hand cards to play, discard, or target with a consumable (all zeros: the
# cards already selected with toggle). The task's legal_actions() lists the legal ones.
ACTION_KINDS = (
    "noop", "select_blind", "skip_blind", "reroll_boss", "play", "discard", "use",
    "sell_joker", "sell_consumable", "move_joker", "move_hand", "cash_out", "buy",
    "buy_and_use", "redeem", "open", "reroll", "end_shop", "pick", "skip_pack", "toggle",
)
ACTION_SPACE = gym.spaces.Dict(
    {
        "kind": gym.spaces.Discrete(len(ACTION_KINDS)),
        "index": gym.spaces.Discrete(MAX_JOKERS),
        "target": gym.spaces.Discrete(MAX_HAND),
        "cards": gym.spaces.MultiBinary(MAX_HAND),
    }
)
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {"kind": 0, "index": 0, "target": 0, "cards": np.zeros(MAX_HAND, dtype=np.int8)}

plugin = plugin_from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
