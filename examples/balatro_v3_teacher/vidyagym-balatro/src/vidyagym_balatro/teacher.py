"""A deterministic scripted teacher for `balatro/full_run` (for `vidyagym train --teacher auto`).

It plays through the environment's own action space (one `{"move": n}` per step, only moves that
legal_actions() lists), so its demonstrations are in the student's format. Its choices are a pure
function of the bridge state, which it reads from the observation or, when a training wrapper has
flattened the observation, from the unwrapped environment's last observation.

Strategy, in order of phase:
- blind select: use planets and tarots that need no target cards, then play the blind (never skip);
- hand: estimate every 1-5 card poker hand from the current hand levels, (hand chips + card chips)
  x hand mult. Play the best one (padded to 5 cards with the lowest spare cards, which cycles the
  deck) when it, or the remaining hands, can still reach the blind; otherwise discard the cards
  that are neither part of the best hand nor of a 4-card flush draw. Cards are selected one at a
  time with toggle, then played or discarded;
- round won: cash out;
- shop: buy the first affordable joker while a slot is free, buy and use a planet when money is
  left over, then leave;
- booster pack: take a joker if there is room, else a planet, else skip.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from . import catalog
from .moves import move
from .tasks import (
    KIND_JOKER, KIND_PLANET, KIND_TAROT, PHASE_BLIND, PHASE_HAND, PHASE_PACK, PHASE_ROUND_EVAL,
    PHASE_SHOP, targets_needed,
)

HANDS = catalog.hands()  # poker_hands rows follow this order
MAX_CANDIDATES = 12  # with a bigger hand, only the 12 most promising cards are combined
SPARE_DOLLARS = 5  # money kept back when buying a planet


def card_chips(rank: int) -> int:
    return 11 if rank == 14 else (10 if rank >= 10 else rank)


def classify(cards: Sequence[tuple[int, int]]) -> tuple[str, list[int]]:
    """The poker hand of up to 5 (rank, suit) cards and the positions of its scoring cards."""

    ranks = [r for r, _ in cards]
    counts = Counter(ranks)
    shape = sorted(counts.values(), reverse=True)
    flush = len(cards) == 5 and len({s for _, s in cards}) == 1
    distinct = sorted(set(ranks))
    straight = len(cards) == 5 and len(distinct) == 5 and (
        distinct[-1] - distinct[0] == 4 or distinct == [2, 3, 4, 5, 14])
    every = list(range(len(cards)))

    def of(n: int) -> list[int]:
        groups = {r for r, c in counts.items() if c >= n}
        return [i for i, r in enumerate(ranks) if r in groups]

    if shape[0] == 5:
        return ("Flush Five" if flush else "Five of a Kind"), every
    if flush and shape[:2] == [3, 2]:
        return "Flush House", every
    if straight and flush:
        return "Straight Flush", every
    if shape[0] == 4:
        return "Four of a Kind", of(4)
    if shape[:2] == [3, 2]:
        return "Full House", every
    if flush:
        return "Flush", every
    if straight:
        return "Straight", every
    if shape[0] == 3:
        return "Three of a Kind", of(3)
    if shape[:2] == [2, 2]:
        return "Two Pair", of(2)
    if shape[0] == 2:
        return "Pair", of(2)
    best = max(every, key=lambda i: (ranks[i], -i))
    return "High Card", [best]


class Teacher:
    """Scripted Balatro player; `act(obs, info, env)` returns `{"move": n}`."""

    def __init__(self, env: Any = None):
        self.env = env

    def reset(self, *_: Any) -> None:
        """Stateless: every decision is recomputed from the state."""

    # ---- reading ----------------------------------------------------------------------

    def _state(self, obs: Any, env: Any) -> Mapping[str, Any]:
        if isinstance(obs, Mapping) and isinstance(obs.get("state"), Mapping):
            return obs["state"]
        raw = getattr(getattr(env or self.env, "unwrapped", None), "_last_observation", None)
        if isinstance(raw, Mapping) and isinstance(raw.get("state"), Mapping):
            return raw["state"]
        raise RuntimeError("the teacher needs the bridge state: pass the raw observation or the env")

    @staticmethod
    def _legal(info: Mapping[str, Any], env: Any) -> Mapping[str, Any] | None:
        legal = info.get("legal_actions") if isinstance(info, Mapping) else None
        if legal is None and env is not None:
            legal = getattr(getattr(env, "unwrapped", env), "legal_actions", None)
        return legal

    # ---- deciding ---------------------------------------------------------------------

    def act(self, obs: Any, info: Mapping[str, Any] | None = None, env: Any = None) -> dict[str, int]:
        state = self._state(obs, env)
        name = self.choose(state)
        legal = self._legal(info or {}, env or self.env)
        if legal and name not in legal:
            for fallback in ("play", "select_blind", "cash_out", "end_shop", "skip_pack", "noop"):
                if fallback in legal:
                    name = fallback
                    break
            else:
                name = sorted(legal)[0]
        return move(name)

    def choose(self, state: Mapping[str, Any]) -> str:
        phase = int(state["phase"])
        if phase == PHASE_BLIND:
            return self._use_free_consumable(state) or "select_blind"
        if phase == PHASE_HAND:
            return self._hand(state)
        if phase == PHASE_ROUND_EVAL:
            return "cash_out"
        if phase == PHASE_SHOP:
            return self._shop(state)
        if phase == PHASE_PACK:
            return self._pack(state)
        return "noop"

    def _use_free_consumable(self, state: Mapping[str, Any]) -> str | None:
        cons = np.asarray(state["consumables"])
        for i in range(int(state["consumable_count"])):
            row = cons[i]
            if int(row[0]) in (KIND_PLANET, KIND_TAROT) and int(row[15]) and not targets_needed(row):
                return f"use_{i}"
        return None

    def _hand(self, state: Mapping[str, Any]) -> str:
        hand = np.asarray(state["hand"])
        n = int(state["hand_count"])
        cards = [(int(hand[t][2]), int(hand[t][3]), bool(hand[t][12])) for t in range(n)]
        levels = np.asarray(state["poker_hands"])
        best_score, best = self._best_hand(cards, levels)
        need = float(state["blind_chips"]) - float(state["chips"])
        hands_left, discards_left = int(state["hands_left"]), int(state["discards_left"])

        if best_score >= need or hands_left <= 1 or discards_left <= 0 or best_score * hands_left >= need:
            target, verb = self._pad(cards, best), "play"
        else:
            target, verb = self._discards(cards, best), "discard"
            if not target:
                target, verb = self._pad(cards, best), "play"

        selected = {t for t in range(n) if int(hand[t][14])}
        extra = sorted(selected - target)
        if extra:
            return f"toggle_{extra[0]}"
        missing = sorted(target - selected)
        if missing:
            return f"toggle_{missing[0]}"
        return verb

    @staticmethod
    def _best_hand(cards: list[tuple[int, int, bool]], levels: np.ndarray) -> tuple[float, list[int]]:
        order = sorted(range(len(cards)), key=lambda t: (-cards[t][0], t))[:MAX_CANDIDATES]
        suit_count = Counter(cards[t][1] for t in range(len(cards)))
        # Keep cards of the most common suits among the candidates when the hand is big.
        if len(cards) > MAX_CANDIDATES:
            order = sorted(range(len(cards)), key=lambda t: (-suit_count[cards[t][1]], -cards[t][0], t))[:MAX_CANDIDATES]
        best_score, best = -1.0, [order[0]] if order else []
        for size in range(1, min(5, len(order)) + 1):
            for combo in combinations(sorted(order), size):
                name, scoring = classify([cards[t][:2] for t in combo])
                row = levels[HANDS.index(name)]
                chips = float(row[1]) + sum(0 if cards[combo[i]][2] else card_chips(cards[combo[i]][0]) for i in scoring)
                score = chips * float(row[2])
                if score > best_score:
                    best_score, best = score, [combo[i] for i in scoring]
        return best_score, best

    @staticmethod
    def _pad(cards: list[tuple[int, int, bool]], keep: list[int]) -> set[int]:
        """The cards to play: the scoring cards, plus the lowest spare cards up to 5."""

        spare = sorted((t for t in range(len(cards)) if t not in keep), key=lambda t: (cards[t][0], t))
        return set(keep) | set(spare[: max(0, 5 - len(keep))])

    @staticmethod
    def _discards(cards: list[tuple[int, int, bool]], keep: list[int]) -> set[int]:
        """Up to 5 of the lowest cards outside the best hand and any 4-card flush draw."""

        suits = Counter(s for _, s, _ in cards)
        suit, count = max(suits.items(), key=lambda kv: (kv[1], -kv[0])) if suits else (0, 0)
        kept = set(keep)
        if count >= 4:
            kept |= {t for t, c in enumerate(cards) if c[1] == suit}
        rest = sorted((t for t in range(len(cards)) if t not in kept), key=lambda t: (cards[t][0], t))
        return set(rest[:5])

    def _shop(self, state: Mapping[str, Any]) -> str:
        shop = np.asarray(state["shop"])
        dollars = int(state["dollars"])
        for i in range(int(state["shop_count"])):
            if int(shop[i][0]) == KIND_JOKER and int(shop[i][15]):
                return f"buy_{i}"
        for i in range(int(state["shop_count"])):
            if int(shop[i][0]) == KIND_PLANET and int(shop[i][15]) and dollars - int(shop[i][6]) >= SPARE_DOLLARS:
                return f"buy_and_use_{i}"
        return self._use_free_consumable(state) or "end_shop"

    def _pack(self, state: Mapping[str, Any]) -> str:
        pack = np.asarray(state["pack"])
        n = int(state["pack_count"])
        for kind in (KIND_JOKER, KIND_PLANET):
            for i in range(n):
                if int(pack[i][0]) == kind and (int(pack[i][15]) or kind == KIND_PLANET):
                    return f"pick_{i}"
        return "skip_pack"


_DEFAULT = Teacher()


def act(obs: Any, info: Mapping[str, Any] | None = None, env: Any = None) -> dict[str, int]:
    """Functional form of Teacher().act."""

    return _DEFAULT.act(obs, info, env)
