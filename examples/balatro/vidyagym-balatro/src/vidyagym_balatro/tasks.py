"""Tasks: start conditions, reward, and termination. They never touch the game directly.

This file is the source of truth for task data: the deck, stake, seed, jokers, money and every
other run parameter are chosen here and reach the bridge through `reset_options`. The bridge
builds exactly that run (bridge/mod/vidyagym_bridge.lua) and holds no task data of its own.

With no arguments `full_run` is a standard Balatro run: Red Deck, White Stake, ante 1 of 8, no
starting jokers, and a random game seed derived from the reset seed. Every parameter of
`FullRun` can be set from `make()`:

    vidyagym.make("balatro/full_run", task_kwargs={
        "deck": "b_black", "stake": "gold",
        "jokers": ["j_blueprint", {"key": "j_baron", "edition": "polychrome", "eternal": True}],
        "dollars": 25, "hands": 5, "discards": (2, 4),
        "vouchers": ["v_overstock_norm"], "consumables": ["c_hex"],
        "bosses": {1: "bl_hook", 8: "bl_final_vessel"}, "ante": 3, "win_ante": 8,
    })
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from vidyagym import ResetResult, TaskResult, Transition

from . import catalog

# Action kinds, in the order of plugin.ACTION_KINDS.
(NOOP, SELECT_BLIND, SKIP_BLIND, REROLL_BOSS, PLAY, DISCARD, USE, SELL_JOKER, SELL_CONSUMABLE,
 MOVE_JOKER, MOVE_HAND, CASH_OUT, BUY, BUY_AND_USE, REDEEM, OPEN, REROLL, END_SHOP, PICK,
 SKIP_PACK, TOGGLE) = range(21)
MAX_HAND = 24
(PHASE_BUSY, PHASE_BLIND, PHASE_HAND, PHASE_ROUND_EVAL, PHASE_SHOP, PHASE_PACK, PHASE_LOST,
 PHASE_WON) = range(8)
KIND_JOKER, KIND_TAROT, KIND_PLANET, KIND_SPECTRAL = 2, 3, 4, 5

SEED_ALPHABET = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"  # the game's own (no 0 or O)
STAKE_NAMES = ("white", "red", "green", "black", "blue", "purple", "orange", "gold")
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS = ("S", "H", "C", "D")
RANK_ALIASES = {"10": "T", "JACK": "J", "QUEEN": "Q", "KING": "K", "ACE": "A"}
EDITIONS = ("foil", "holo", "polychrome", "negative")
SEALS = ("Gold", "Red", "Blue", "Purple")
# Starting parameters set as absolute values (after the deck's and stake's own changes).
MODIFIERS = ("dollars", "hands", "discards", "hand_size", "joker_slots", "consumable_slots",
             "reroll_cost", "ante_scaling")
# The game's challenge rules; the ones in RULES_WITH_VALUE need a value.
RULES = ("no_reward", "no_reward_specific", "no_extra_hand_money", "no_interest", "no_shop_jokers",
         "inflation", "debuff_played_cards", "flipped_cards", "discard_cost", "all_eternal",
         "chips_dollar_cap", "set_eternal_ante", "set_joker_slots_ante")
RULES_WITH_VALUE = ("no_reward_specific", "flipped_cards", "discard_cost", "set_eternal_ante",
                    "set_joker_slots_ante")

Range = int | tuple[int, int]
Choice = str | Sequence[str]


def _pick_range(rng: random.Random, value: Range) -> int:
    if isinstance(value, Sequence) and not isinstance(value, str):
        lo, hi = int(value[0]), int(value[1])
        return rng.randint(min(lo, hi), max(lo, hi))
    return int(value)


def _pick(rng: random.Random, value: Choice) -> str:
    if isinstance(value, str):
        return value
    options = list(value)
    if not options:
        raise ValueError("empty choice list")
    return rng.choice(options)


def _stake(value: int | str) -> int:
    if isinstance(value, str):
        low = value.lower().removesuffix(" stake").removesuffix("_stake").removeprefix("stake_")
        if low in STAKE_NAMES:
            return STAKE_NAMES.index(low) + 1
        if low.isdigit():
            value = int(low)
        else:
            raise ValueError(f"unknown stake {value!r}; use 1-8 or one of {STAKE_NAMES}")
    if not 1 <= int(value) <= 8:
        raise ValueError("stake must be 1-8")
    return int(value)


def _card(spec: str | Mapping[str, Any]) -> dict[str, Any]:
    """A playing card from 'AS', '10H', 'T_D', or {'rank', 'suit', 'enhancement', 'edition', 'seal'}."""

    if isinstance(spec, str):
        text = spec.upper().replace("_", "").replace(" ", "")
        rank, suit = text[:-1], text[-1]
        if suit not in SUITS and text[0] in SUITS:
            suit, rank = text[0], text[1:]
        extra: Mapping[str, Any] = {}
    else:
        rank, suit, extra = str(spec["rank"]).upper(), str(spec["suit"]).upper()[:1], spec
    rank = RANK_ALIASES.get(rank, rank)
    if rank not in RANKS or suit not in SUITS:
        raise ValueError(f"bad playing card {spec!r}; use e.g. 'AS', '10H', 'QD'")
    enh = extra.get("enhancement")
    if enh is not None:
        enh = catalog.resolve(str(enh), catalog.of_set("Enhanced"), "enhancement")
    edition = extra.get("edition")
    if edition is not None and edition not in EDITIONS:
        raise ValueError(f"edition must be one of {EDITIONS}")
    seal = extra.get("seal")
    if seal is not None:
        seal = str(seal).capitalize()
        if seal not in SEALS:
            raise ValueError(f"seal must be one of {SEALS}")
    return {"s": suit, "r": rank, "e": enh, "d": edition, "g": seal}


@dataclass(frozen=True)
class Run:
    """Everything the bridge needs to build the run (sent as reset options)."""

    seed: str
    deck: str
    stake: int
    jokers: list[dict[str, Any]]
    consumables: list[dict[str, Any]]
    vouchers: list[str]
    tags: list[str]
    modifiers: dict[str, Any]
    rules: list[dict[str, Any]]
    banned: list[str]
    deck_cards: list[dict[str, Any]] | None
    deck_filter: dict[str, Any] | None
    ante: int
    win_ante: int
    bosses: dict[str, str]
    hand_levels: dict[str, int]
    game_speed: float = 4.0
    unlock_all: bool = True


class FullRun:
    """Play a whole Balatro run: beat every blind up to the winning ante.

    Parameters (all optional; pass them as `task_kwargs` to `vidyagym.make`). Lists marked
    "choice" may be a single value or a list to draw one from per episode; ranges are an int
    or (min, max).

    - `seed`: the game seed (8 characters of 1-9, A-Z without O), or None for one derived from the
      reset seed. Same seed and options give the same run.
    - `deck` (choice): deck key, short name or display name ("b_red", "red", "Red Deck"); "random"
      for any deck. Default "b_red".
    - `stake` (choice): 1-8 or white, red, green, black, blue, purple, orange, gold. Default 1.
    - `jokers`: starting jokers, each a key/name or {"key", "edition", "eternal", "perishable",
      "rental", "pinned"}. `random_jokers` (range) adds that many random jokers drawn by
      `joker_rarity_weights` ({1: common, 2: uncommon, 3: rare, 4: legendary}).
    - `consumables`: starting tarot/planet/spectral cards (key/name or {"key", "edition"});
      `random_consumables` (range) adds random ones from `consumable_sets`.
    - `vouchers`: vouchers redeemed at the start; `random_vouchers` (range) adds random base-tier ones.
    - `tags`: skip tags granted at the start (e.g. "tag_negative").
    - `dollars`, `hands`, `discards`, `hand_size`, `joker_slots`, `consumable_slots`,
      `reroll_cost` (range each), `ante_scaling` (blind size multiplier): absolute starting
      values, replacing the deck's and stake's. None keeps the normal value.
    - `ante`: starting ante (default 1); `win_ante`: the ante whose boss wins the run (default 8).
    - `bosses`: {ante: boss key or list} forcing the boss blind of an ante.
    - `banned`: keys removed from every pool (jokers, consumables, vouchers, tags, boss blinds).
    - `deck_cards`: an explicit deck, e.g. ["AS", "AH", {"rank": "K", "suit": "S",
      "enhancement": "m_glass", "edition": "foil", "seal": "Red"}]. Or `deck_filter`:
      {"ranks", "suits", "no_ranks", "no_suits", "enhancement", "edition", "seal"} applied to the
      deck's normal 52 cards.
    - `rules`: the game's challenge rules, ids or {"id", "value"}: no_reward, no_interest,
      no_extra_hand_money, no_shop_jokers, inflation, debuff_played_cards, all_eternal,
      chips_dollar_cap, discard_cost, flipped_cards, set_eternal_ante, set_joker_slots_ante,
      no_reward_specific.
    - `hand_levels`: extra levels per poker hand at the start, e.g. {"Flush": 2}.
    - `game_speed`: the game's animation speed (1, 2, 4 are the menu's choices; default 4). Set in
      memory only.
    - `unlock_all`: make every card available in pools for this run, in memory (default True, so
      runs do not depend on the profile's unlocks). False uses the profile's own unlocks.
    - `max_steps`: episode step limit (one step is one decision).
    - Reward: `blind_bonus` per blind beaten, `score_scale` times the best fraction of the
      current blind's score reached, `ante_bonus` per ante cleared, `win_bonus` for winning,
      `loss_penalty` for losing.
    """

    id = "full_run"

    def __init__(
        self,
        seed: str | None = None,
        deck: Choice = "b_red",
        stake: int | str | Sequence[int | str] = 1,
        jokers: Sequence[str | Mapping[str, Any]] = (),
        random_jokers: Range = 0,
        joker_rarity_weights: Mapping[int, float] | None = None,
        consumables: Sequence[str | Mapping[str, Any]] = (),
        random_consumables: Range = 0,
        consumable_sets: Sequence[str] = ("Tarot", "Planet"),
        vouchers: Sequence[str] = (),
        random_vouchers: Range = 0,
        tags: Sequence[str] = (),
        dollars: Range | None = None,
        hands: Range | None = None,
        discards: Range | None = None,
        hand_size: Range | None = None,
        joker_slots: Range | None = None,
        consumable_slots: Range | None = None,
        reroll_cost: Range | None = None,
        ante_scaling: float | None = None,
        ante: Range = 1,
        win_ante: int = 8,
        bosses: Mapping[int | str, Choice] | None = None,
        banned: Sequence[str] = (),
        deck_cards: Sequence[str | Mapping[str, Any]] | None = None,
        deck_filter: Mapping[str, Any] | None = None,
        rules: Sequence[str | Mapping[str, Any]] = (),
        hand_levels: Mapping[str, int] | None = None,
        game_speed: float = 4.0,
        unlock_all: bool = True,
        max_steps: int = 2000,
        blind_bonus: float = 1.0,
        score_scale: float = 0.5,
        ante_bonus: float = 1.0,
        win_bonus: float = 10.0,
        loss_penalty: float = 1.0,
    ):
        if seed is not None and (not seed or any(c not in SEED_ALPHABET for c in seed.upper()) or len(seed) > 8):
            raise ValueError("seed must be 1-8 characters from 1-9 and A-Z (no 0 or O)")
        self.seed = seed.upper() if seed else None
        self.deck = deck
        self.stake = stake
        backs = catalog.of_set("Back")
        for d in [deck] if isinstance(deck, str) else list(deck):
            if d != "random":
                catalog.resolve(d, backs, "deck")
        for s in [stake] if isinstance(stake, (int, str)) else list(stake):
            _stake(s)
        self.jokers = [self._joker(j) for j in jokers]
        self.random_jokers = random_jokers
        self.joker_rarity_weights = {int(k): float(v) for k, v in (joker_rarity_weights or {1: 0.70, 2: 0.25, 3: 0.05}).items()}
        self.consumables = [self._consumable(c) for c in consumables]
        self.random_consumables = random_consumables
        self.consumable_sets = tuple(consumable_sets)
        for s in self.consumable_sets:
            if s not in ("Tarot", "Planet", "Spectral"):
                raise ValueError("consumable_sets may hold Tarot, Planet and Spectral")
        self.vouchers = [catalog.resolve(v, catalog.of_set("Voucher"), "voucher") for v in vouchers]
        self.random_vouchers = random_vouchers
        self.tags = [catalog.resolve(t, catalog.tags(), "tag") for t in tags]
        self.modifier_values = {
            "dollars": dollars, "hands": hands, "discards": discards, "hand_size": hand_size,
            "joker_slots": joker_slots, "consumable_slots": consumable_slots,
            "reroll_cost": reroll_cost, "ante_scaling": ante_scaling,
        }
        self.ante = ante
        self.win_ante = int(win_ante)
        if self.win_ante < 1:
            raise ValueError("win_ante must be at least 1")
        boss_keys = {k: b for k, b in catalog.blinds().items() if b["boss"]}
        self.bosses: dict[int, list[str]] = {}
        for a, b in (bosses or {}).items():
            names = [b] if isinstance(b, str) else list(b)
            self.bosses[int(a)] = [catalog.resolve(n, boss_keys, "boss blind") for n in names]
        everything = {**catalog.centers(), **catalog.tags(), **catalog.blinds()}
        self.banned = [catalog.resolve(k, everything, "key") for k in banned]
        self.deck_cards = [_card(c) for c in deck_cards] if deck_cards is not None else None
        self.deck_filter = self._filter(deck_filter) if deck_filter else None
        self.rules = [self._rule(r) for r in rules]
        self.hand_levels = {}
        for name, n in (hand_levels or {}).items():
            if name not in catalog.hands():
                raise ValueError(f"unknown poker hand {name!r}; known: {catalog.hands()}")
            self.hand_levels[name] = int(n)
        if not 0.1 <= float(game_speed) <= 64:
            raise ValueError("game_speed must be between 0.1 and 64")
        self.game_speed, self.unlock_all = float(game_speed), bool(unlock_all)
        self.max_steps = int(max_steps)
        self.blind_bonus, self.score_scale, self.ante_bonus = float(blind_bonus), float(score_scale), float(ante_bonus)
        self.win_bonus, self.loss_penalty = float(win_bonus), float(loss_penalty)
        self.run: Run | None = None

    # ---- parameters --------------------------------------------------------------------

    @staticmethod
    def _joker(spec: str | Mapping[str, Any]) -> dict[str, Any]:
        spec = {"key": spec} if isinstance(spec, str) else dict(spec)
        unknown = set(spec) - {"key", "edition", "eternal", "perishable", "rental", "pinned"}
        if unknown:
            raise ValueError(f"unknown joker fields {sorted(unknown)}")
        key = catalog.resolve(spec["key"], catalog.of_set("Joker"), "joker")
        edition = spec.get("edition")
        if edition is not None and edition not in EDITIONS:
            raise ValueError(f"edition must be one of {EDITIONS}")
        return {"key": key, "edition": edition, "eternal": bool(spec.get("eternal", False)),
                "perishable": bool(spec.get("perishable", False)), "rental": bool(spec.get("rental", False)),
                "pinned": bool(spec.get("pinned", False))}

    @staticmethod
    def _consumable(spec: str | Mapping[str, Any]) -> dict[str, Any]:
        spec = {"key": spec} if isinstance(spec, str) else dict(spec)
        key = catalog.resolve(spec["key"], catalog.of_set("Tarot", "Planet", "Spectral"), "consumable")
        edition = spec.get("edition")
        if edition is not None and edition not in EDITIONS:
            raise ValueError(f"edition must be one of {EDITIONS}")
        return {"key": key, "edition": edition}

    @staticmethod
    def _filter(spec: Mapping[str, Any]) -> dict[str, Any]:
        unknown = set(spec) - {"ranks", "suits", "no_ranks", "no_suits", "enhancement", "edition", "seal"}
        if unknown:
            raise ValueError(f"unknown deck_filter fields {sorted(unknown)}")

        def ranks(v):
            if v is None:
                return None
            out = [RANK_ALIASES.get(str(r).upper(), str(r).upper()) for r in v]
            if any(r not in RANKS for r in out):
                raise ValueError(f"ranks must be from {RANKS}")
            return out

        def suits(v):
            if v is None:
                return None
            out = [str(s).upper()[:1] for s in v]
            if any(s not in SUITS for s in out):
                raise ValueError(f"suits must be from {SUITS}")
            return out

        card = _card({"rank": "A", "suit": "S", **{k: spec[k] for k in ("enhancement", "edition", "seal") if k in spec}})
        return {"yes_ranks": ranks(spec.get("ranks")), "no_ranks": ranks(spec.get("no_ranks")),
                "yes_suits": suits(spec.get("suits")), "no_suits": suits(spec.get("no_suits")),
                "enhancement": card["e"], "edition": card["d"], "seal": card["g"]}

    @staticmethod
    def _rule(spec: str | Mapping[str, Any]) -> dict[str, Any]:
        spec = {"id": spec} if isinstance(spec, str) else dict(spec)
        if spec["id"] not in RULES:
            raise ValueError(f"unknown rule {spec['id']!r}; known: {RULES}")
        if spec["id"] in RULES_WITH_VALUE and spec.get("value") is None:
            raise ValueError(f"rule {spec['id']} needs a value")
        return {"id": spec["id"], "value": spec.get("value")}

    def _weighted_jokers(self, rng: random.Random, n: int, taken: set[str], banned: set[str]) -> list[dict[str, Any]]:
        pool = [c for k, c in catalog.of_set("Joker").items() if k not in banned]
        out = []
        for _ in range(n):
            candidates = [(c, self.joker_rarity_weights.get(int(c["rarity"]), 0.0)) for c in pool if c["key"] not in taken]
            candidates = [(c, w) for c, w in candidates if w > 0]
            if not candidates:
                break
            card = rng.choices([c for c, _ in candidates], weights=[w for _, w in candidates])[0]
            taken.add(card["key"])
            out.append(self._joker(card["key"]))
        return out

    def make_run(self, seed: int) -> Run:
        """The run for this reset seed: deterministic given the seed and the parameters."""

        rng = random.Random(seed)
        game_seed = self.seed or "".join(rng.choice(SEED_ALPHABET) for _ in range(8))
        backs = catalog.of_set("Back")
        deck = _pick(rng, self.deck)
        deck = rng.choice(sorted(k for k in backs if k != "b_challenge")) if deck == "random" else catalog.resolve(deck, backs, "deck")
        stake = _stake(self.stake if isinstance(self.stake, (int, str)) else rng.choice(list(self.stake)))
        banned = set(self.banned)

        jokers = list(self.jokers)
        jokers += self._weighted_jokers(rng, _pick_range(rng, self.random_jokers), {j["key"] for j in jokers}, banned)
        consumables = list(self.consumables)
        pool = sorted(k for k, c in catalog.of_set(*self.consumable_sets).items() if k not in banned and k != "c_soul" and k != "c_black_hole")
        for _ in range(_pick_range(rng, self.random_consumables)):
            if pool:
                consumables.append(self._consumable(rng.choice(pool)))
        vouchers = list(self.vouchers)
        base = sorted(k for k, v in catalog.of_set("Voucher").items() if not v["requires"] and k not in banned and k not in vouchers)
        for _ in range(_pick_range(rng, self.random_vouchers)):
            if base:
                vouchers.append(base.pop(rng.randrange(len(base))))

        modifiers = {}
        for name, value in self.modifier_values.items():
            if value is None:
                continue
            modifiers[name] = float(value) if name == "ante_scaling" else _pick_range(rng, value)
        ante = max(1, _pick_range(rng, self.ante))
        bosses = {str(a): rng.choice(keys) for a, keys in sorted(self.bosses.items())}
        return Run(
            seed=game_seed, deck=deck, stake=stake, jokers=jokers, consumables=consumables,
            vouchers=vouchers, tags=list(self.tags), modifiers=modifiers, rules=list(self.rules),
            banned=sorted(banned), deck_cards=self.deck_cards, deck_filter=self.deck_filter,
            ante=ante, win_ante=max(self.win_ante, ante), bosses=bosses, hand_levels=dict(self.hand_levels),
            game_speed=self.game_speed, unlock_all=self.unlock_all,
        )

    # ---- start -------------------------------------------------------------------------

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        self.run = self.make_run(seed or 0)
        return asdict(self.run)

    def start_matches(self, state: Mapping[str, Any]) -> bool | str:
        """True when `state` is the run reset_options() asked for, at its first blind choice.

        A cold boot that answers before the run is built (main menu, splash, a run still dealing)
        fails here, and begin() turns that into a failed reset instead of a bad episode.
        """
        run = self.run
        problems = []
        if int(state["phase"]) != PHASE_BLIND:
            problems.append(f"phase {int(state['phase'])} is not blind select ({PHASE_BLIND})")
        if int(state["won"]) or int(state["lost"]):
            problems.append("the run is already over")
        expect = {"ante": run.ante, "win_ante": run.win_ante, "stake": run.stake, "round": 0,
                  "hand_count": 0, "joker_count": len(run.jokers),
                  "consumable_count": len(run.consumables)}
        # Starting tags (e.g. Economy) change money and negative cards add slots, so those values
        # are only exact without them.
        if "dollars" in run.modifiers and not run.tags:
            expect["dollars"] = int(run.modifiers["dollars"])
        if not any(c.get("edition") == "negative" for c in run.jokers + run.consumables):
            for key in ("joker_slots", "consumable_slots"):
                if key in run.modifiers:
                    expect[key] = int(run.modifiers[key])
        if run.deck_cards is not None:
            expect["deck_count"] = len(run.deck_cards)
        for key, want in expect.items():
            if int(state[key]) != want:
                problems.append(f"{key} is {int(state[key])}, expected {want}")
        if int(state["deck_count"]) <= 0:
            problems.append("the deck is empty")
        return "; ".join(problems) or True

    def begin(self, initial: ResetResult) -> None:
        state = initial.observation["state"]
        verdict = self.start_matches(state)
        if verdict is not True:
            raise RuntimeError(f"reset did not reach the configured start state: {verdict}")
        self.start_ante = int(state["ante"]) or 1
        self.blinds_total = max(1, 3 * (int(state["win_ante"]) - self.start_ante + 1))
        self.blinds_beaten = 0
        self.best_fraction = 0.0
        self.round = int(state["round"])
        self.top_ante = int(state["ante"])

    # ---- observation -------------------------------------------------------------------

    def describe(self, state: Mapping[str, Any]) -> str:
        run = self.run
        head = "Goal: win the run (beat the boss blind of the last ante)."
        if run:
            back = catalog.centers()[run.deck]["name"]
            head = (f"Goal: beat the ante {int(state['win_ante']) or run.win_ante} boss blind. {back}, "
                    f"{STAKE_NAMES[run.stake - 1].capitalize()} Stake, seed {run.seed}.")
        how = ""
        if int(state["phase"]) == PHASE_HAND:
            picked = sum(int(row[14]) for row in np.asarray(state["hand"])[: int(state["hand_count"])])
            how = (f"\nTo play or discard, first select up to 5 hand cards one at a time with toggle "
                   f"({picked} selected now); play/discard then acts on the selection. A poker hand "
                   f"of several cards scores far more than a single card.")
        return f"{head}{how}\n{state['summary']}"[:8192]

    def legal_actions(self, observation: Mapping[str, Any]) -> dict[str, tuple[dict[str, Any], str]]:
        """Every decision a player could make now, one game button (or card selection) each."""

        state = observation["state"]
        phase = int(state["phase"])
        moves: dict[str, tuple[dict[str, Any], str]] = {}

        def act(kind: int, index: int = 0, target: int = 0, cards: Sequence[int] = ()) -> dict[str, Any]:
            mask = np.zeros(MAX_HAND, dtype=np.int8)
            mask[list(cards)] = 1
            return {"kind": kind, "index": index, "target": target, "cards": mask}

        hand = np.asarray(state["hand"])
        n_hand = int(state["hand_count"])

        def card_name(row) -> str:
            kind, ident = int(row[0]), int(row[1])
            if kind == 1:
                rank = {11: "J", 12: "Q", 13: "K", 14: "A"}.get(int(row[2]), str(int(row[2])))
                return rank + "SHCD"[int(row[3]) - 1] if 1 <= int(row[3]) <= 4 else rank
            return catalog.name_of("centers", ident)

        selected = [t for t in range(n_hand) if int(hand[t][14])]
        chosen = " ".join(card_name(hand[t]) for t in selected)

        def toggles():
            """Select or deselect one hand card; play, discard and targeted cards use the selection."""

            for t in range(n_hand):
                verb = "deselect" if t in selected else "select"
                if t in selected or len(selected) < 5:
                    moves[f"toggle_{t}"] = (act(TOGGLE, target=t), f"{verb} {card_name(hand[t])}")

        def targeted(rows, i: int, kind: int, base: str, label: str):
            """A consumable use; cards that need targets act on the selected hand cards."""

            key = catalog.key_of("centers", int(rows[i][1])) or ""
            need = catalog.centers().get(key, {}).get("max_highlighted")
            if need and n_hand > 0:
                if 0 < len(selected) <= int(need):
                    moves[f"{base}_{i}"] = (act(kind, i), f"{label} on {chosen}")
            elif int(rows[i][15]) or phase == PHASE_PACK:
                moves[f"{base}_{i}"] = (act(kind, i), label)

        def own_cards():
            jokers, cons = np.asarray(state["jokers"]), np.asarray(state["consumables"])
            for i in range(int(state["joker_count"])):
                if jokers[i][15]:
                    moves[f"sell_joker_{i}"] = (act(SELL_JOKER, i), f"sell {card_name(jokers[i])} for ${int(jokers[i][7])}")
                if i + 1 < int(state["joker_count"]):
                    moves[f"move_joker_{i}_to_{i + 1}"] = (act(MOVE_JOKER, i, i + 1), f"swap jokers {i} and {i + 1}")
            for i in range(int(state["consumable_count"])):
                moves[f"sell_consumable_{i}"] = (act(SELL_CONSUMABLE, i), f"sell {card_name(cons[i])} for ${int(cons[i][7])}")
                if phase in (PHASE_HAND, PHASE_SHOP, PHASE_BLIND, PHASE_PACK):
                    if int(cons[i][15]) or (catalog.centers().get(catalog.key_of("centers", int(cons[i][1])) or "", {}).get("max_highlighted") and n_hand):
                        targeted(cons, i, USE, "use", f"use {card_name(cons[i])}")

        if phase == PHASE_BLIND:
            moves["select_blind"] = (act(SELECT_BLIND), "play the next blind")
            if int(state["blind_on_deck"]) in (1, 2):
                tag = catalog.name_of("tags", int(state["small_tag"] if int(state["blind_on_deck"]) == 1 else state["big_tag"]))
                moves["skip_blind"] = (act(SKIP_BLIND), f"skip this blind for the {tag}")
            if int(state["can_reroll_boss"]):
                moves["reroll_boss"] = (act(REROLL_BOSS), "reroll the boss blind for $10")
            own_cards()
        elif phase == PHASE_HAND:
            toggles()
            if 1 <= len(selected) <= 5:
                moves["play"] = (act(PLAY), f"play the {len(selected)} selected card(s): {chosen}")
                if int(state["discards_left"]) > 0:
                    moves["discard"] = (act(DISCARD), f"discard the {len(selected)} selected card(s): {chosen}")
            own_cards()
        elif phase == PHASE_ROUND_EVAL:
            moves["cash_out"] = (act(CASH_OUT), "cash out and go to the shop")
        elif phase == PHASE_SHOP:
            shop = np.asarray(state["shop"])
            for i in range(int(state["shop_count"])):
                if shop[i][15]:
                    moves[f"buy_{i}"] = (act(BUY, i), f"buy {card_name(shop[i])} for ${int(shop[i][6])}")
                    if int(shop[i][0]) == KIND_PLANET:
                        moves[f"buy_and_use_{i}"] = (act(BUY_AND_USE, i), f"buy and use {card_name(shop[i])}")
            vouchers, boosters = np.asarray(state["vouchers"]), np.asarray(state["boosters"])
            for i in range(int(state["voucher_count"])):
                if vouchers[i][15]:
                    moves[f"redeem_{i}"] = (act(REDEEM, i), f"redeem {card_name(vouchers[i])} for ${int(vouchers[i][6])}")
            for i in range(int(state["booster_count"])):
                if boosters[i][15]:
                    moves[f"open_{i}"] = (act(OPEN, i), f"open {card_name(boosters[i])} for ${int(boosters[i][6])}")
            if int(state["dollars"]) >= int(state["reroll_cost"]):
                moves["reroll"] = (act(REROLL), f"reroll the shop for ${int(state['reroll_cost'])}")
            moves["end_shop"] = (act(END_SHOP), "leave the shop")
            own_cards()
        elif phase == PHASE_PACK:
            pack = np.asarray(state["pack"])
            for i in range(int(state["pack_count"])):
                kind = int(pack[i][0])
                label = f"take {card_name(pack[i])}"
                if kind in (KIND_TAROT, KIND_SPECTRAL, KIND_PLANET):
                    targeted(pack, i, PICK, "pick", label)
                elif pack[i][15]:
                    moves[f"pick_{i}"] = (act(PICK, i), label)
            toggles()
            moves["skip_pack"] = (act(SKIP_PACK), "skip the rest of the pack")
            own_cards()
        else:
            moves["wait"] = (act(NOOP), "wait")
        return moves

    # ---- reward ------------------------------------------------------------------------

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kinds = [event.kind for event in transition.events]
        won = bool(int(state["won"])) or "run_won" in kinds
        lost = (bool(int(state["lost"])) or "game_over" in kinds) and not won
        beaten = kinds.count("blind_defeated")
        self.blinds_beaten += beaten

        rnd = int(state["round"])
        if rnd != self.round:
            self.round, self.best_fraction = rnd, 0.0
        need = float(state["blind_chips"])
        fraction = min(1.0, float(state["chips"]) / need) if need > 0 and int(state["phase"]) == PHASE_HAND else 0.0
        gained = max(0.0, fraction - self.best_fraction) if beaten == 0 else 0.0
        self.best_fraction = max(self.best_fraction, fraction) if beaten == 0 else 0.0

        ante = int(state["ante"])
        antes_up = max(0, ante - self.top_ante)
        self.top_ante = max(self.top_ante, ante)
        progress = 1.0 if won else min(0.99, (self.blinds_beaten + self.best_fraction) / self.blinds_total)
        return TaskResult(
            reward_terms={
                "blind": self.blind_bonus * beaten,
                "score": self.score_scale * gained,
                "ante": self.ante_bonus * antes_up,
                "win": self.win_bonus if won else 0.0,
                "loss": -self.loss_penalty if lost else 0.0,
            },
            terminated=won or lost,
            reason="won" if won else ("lost" if lost else None),
            metrics={
                "ante": float(ante),
                "round": float(rnd),
                "blinds_beaten": float(self.blinds_beaten),
                "dollars": float(state["dollars"]),
                "chips": float(state["chips"]),
            },
            progress=progress,
            success=won,
        )


TASKS = {"full_run": FullRun}
