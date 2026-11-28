"""Tasks: start conditions, reward, and termination. They never touch the game directly.

This file is the source of truth for task data: the character, boss, deck, relics, potions, HP and
seed are all chosen here and reach the bridge through `reset_options`. The bridge builds exactly
that fight (bridge/mod/Game.cs) and holds no task data of its own.

Every parameter of `BossFight` can be set from `make()`:

    vidyagym.make("sts2/boss_fight", task_kwargs={
        "character": "SILENT",                 # or a list to draw from, or None for any
        "boss": ["QUEEN_BOSS", "AEONGLASS_BOSS"],
        "deck_size": (20, 25),
        "upgrade_chance": 0.5,
        "extra_relics": 3,
    })
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from vidyagym import ResetResult, TaskResult, Transition

from . import catalog

# Action kinds, in the order of plugin.ACTION_KINDS.
NOOP, PLAY, END_TURN, POTION, CHOOSE, CONFIRM, SKIP = range(7)
PHASE_PLAY, PHASE_CHOICE, PHASE_WON, PHASE_LOST = 1, 3, 4, 5
TARGET_ANY_ENEMY = 2

Range = int | tuple[int, int]
FRange = float | tuple[float, float]


@dataclass(frozen=True)
class DeckCard:
    id: str
    upgrades: int = 0


@dataclass(frozen=True)
class Fight:
    """Everything the bridge needs to build the fight (sent as reset options)."""

    character: str
    encounter: str
    act: str
    deck: list[DeckCard]
    relics: list[str]
    potions: list[str]
    potion_slots: int
    max_hp: int
    hp: int
    ascension: int
    seed: int = field(default=0)
    fast_mode: str = "instant"


def _pick_range(rng: random.Random, value: Range) -> int:
    if isinstance(value, Sequence):
        lo, hi = int(value[0]), int(value[1])
        return rng.randint(min(lo, hi), max(lo, hi))
    return int(value)


def _pick_frange(rng: random.Random, value: FRange) -> float:
    if isinstance(value, Sequence):
        lo, hi = float(value[0]), float(value[1])
        return rng.uniform(min(lo, hi), max(lo, hi))
    return float(value)


def _choices(value: str | Sequence[str] | None, everything: Sequence[str], what: str) -> list[str]:
    if value is None:
        return sorted(everything)
    names = [value] if isinstance(value, str) else list(value)
    unknown = [n for n in names if n not in everything]
    if unknown:
        raise ValueError(f"unknown {what}: {unknown}; known: {sorted(everything)}")
    return names


def _weighted(rng: random.Random, items: list[dict], weights: Mapping[str, float]) -> dict | None:
    """One item, chosen by the weight of its rarity (rarities without weight are excluded)."""

    pool = [(item, float(weights.get(item["rarity"], 0.0))) for item in items]
    pool = [(item, w) for item, w in pool if w > 0]
    if not pool:
        return None
    return rng.choices([item for item, _ in pool], weights=[w for _, w in pool])[0]


def make_fight(seed: int, task: BossFight) -> Fight:
    """The fight for this seed: deterministic given the seed and the task's parameters."""

    rng = random.Random(seed)
    chars = catalog.characters()
    character = rng.choice(_choices(task.character, list(chars), "character"))
    info = chars[character]

    bosses = catalog.bosses()
    if task.boss is None:
        candidates = [b for b, e in bosses.items() if task.acts is None or e["act"] in task.acts]
        if not candidates:
            raise ValueError(f"no boss in acts {task.acts}")
        encounter = rng.choice(sorted(candidates))
    else:
        encounter = rng.choice(_choices(task.boss, list(catalog.encounters()), "encounter"))
    act = catalog.encounters()[encounter]["act"]

    cards = catalog.cards()
    if task.deck is not None:
        deck = [DeckCard(c) if isinstance(c, str) else DeckCard(c["id"], int(c.get("upgrades", 0))) for c in task.deck]
        for card in deck:
            if card.id not in cards:
                raise ValueError(f"unknown card {card.id!r}")
    else:
        pools = {info["card_pool"]} | ({"COLORLESS_CARD_POOL"} if task.colorless else set())
        pools |= set(task.extra_pools)
        candidates = [
            c
            for c in cards.values()
            if c["pool"] in pools
            and c["target"] not in task.exclude_targets
            and c["id"] not in task.exclude_cards
        ]
        size = max(1, _pick_range(rng, task.deck_size))
        ids = list(info["starting_deck"]) if task.starter_cards else []
        ids = ids[:size]
        taken: set[str] = set()
        while len(ids) < size:
            card = _weighted(rng, [c for c in candidates if not (task.unique and c["id"] in taken)], task.rarity_weights)
            if card is None:
                break
            ids.append(card["id"])
            taken.add(card["id"])
        rng.shuffle(ids)
        deck = []
        for card_id in ids:
            top = int(cards[card_id]["max_upgrade"])
            upgrades = 1 if top > 0 and rng.random() < task.upgrade_chance else 0
            deck.append(DeckCard(card_id, min(upgrades, top)))

    relic_info = catalog.relics()
    if task.relics is not None:
        relics = list(task.relics)
        for r in relics:
            if r not in relic_info:
                raise ValueError(f"unknown relic {r!r}")
    else:
        relics = list(info["starting_relics"]) if task.starter_relic else []
        pools = {"SHARED_RELIC_POOL", info["relic_pool"]}
        candidates = [r for r in relic_info.values() if r["pool"] in pools and r["id"] not in relics and r["id"] not in task.exclude_relics]
        for _ in range(_pick_range(rng, task.extra_relics)):
            relic = _weighted(rng, candidates, task.relic_weights)
            if relic is None:
                break
            relics.append(relic["id"])
            candidates.remove(relic)

    potion_info = catalog.potions()
    slots = int(task.potion_slots)
    if task.potions is not None:
        potions = list(task.potions)
        for p in potions:
            if p not in potion_info:
                raise ValueError(f"unknown potion {p!r}")
        slots = max(slots, len(potions))
    else:
        pools = {"SHARED_POTION_POOL", info["potion_pool"]}
        candidates = [p for p in potion_info.values() if p["pool"] in pools and p["usage"] in ("CombatOnly", "AnyTime")]
        potions = []
        for _ in range(min(slots, _pick_range(rng, task.potion_count))):
            potion = _weighted(rng, candidates, task.potion_weights)
            if potion is None:
                break
            potions.append(potion["id"])

    max_hp = int(task.max_hp) if task.max_hp is not None else int(info["starting_hp"])
    hp = max(1, min(max_hp, round(max_hp * _pick_frange(rng, task.hp_fraction))))
    return Fight(
        character=character,
        encounter=encounter,
        act=act,
        deck=deck,
        relics=relics,
        potions=potions,
        potion_slots=slots,
        max_hp=max_hp,
        hp=hp,
        ascension=int(task.ascension),
        seed=rng.randrange(2**40),
        fast_mode=task.fast_mode,
    )


class BossFight:
    """Fight one boss with a random deck; win by killing every enemy.

    Parameters (all optional; pass them as `task_kwargs` to `vidyagym.make`):

    - `character`: character id, a list to draw from, or None for any of the six.
    - `boss`: encounter id (any encounter in `catalog.encounters()`), a list, or None for any boss.
    - `acts`: with `boss=None`, only bosses of these acts (OVERGROWTH, UNDERDOCKS, HIVE, GLORY).
    - `deck`: an explicit deck (card ids or `{"id", "upgrades"}`), replacing the random one.
    - `deck_size`: deck size or (min, max); `starter_cards`: begin from the character's starting
      deck and fill up with random cards; `rarity_weights`: draw weight per card rarity;
      `colorless`: also draw colorless cards; `extra_pools`: more card pools to draw from;
      `unique`: no duplicate random cards; `upgrade_chance`: chance each card is upgraded;
      `exclude_cards`, `exclude_targets`: cards never drawn (multiplayer-only targets by default).
    - `relics`: explicit relic list; else `starter_relic` plus `extra_relics` random ones drawn by
      `relic_weights`; `exclude_relics`.
    - `potions`: explicit potion list; else `potion_count` random ones by `potion_weights`;
      `potion_slots`: belt size.
    - `max_hp` (default: the character's), `hp_fraction`: starting HP as a fraction of max HP.
    - `ascension`: 0-10.
    - `fast_mode`: the game's own animation-speed preference, set in memory for the fight:
      instant (default: the game skips its animation waits, so a step takes well under a second),
      fast (the fastest choice in the game's menu; an enemy turn takes about 3 s) or normal.
    - `max_steps`: episode step limit (one step is one decision).
    - Reward: `damage_scale` times the best fraction of enemy HP removed so far,
      `win_bonus` on a win, `loss_penalty` on a loss, `hp_scale` times HP lost (as a fraction).
    """

    id = "boss_fight"

    def __init__(
        self,
        character: str | Sequence[str] | None = None,
        boss: str | Sequence[str] | None = None,
        acts: Sequence[str] | None = None,
        deck: Sequence[str | Mapping[str, Any]] | None = None,
        deck_size: Range = (15, 25),
        starter_cards: bool = True,
        rarity_weights: Mapping[str, float] | None = None,
        colorless: bool = False,
        extra_pools: Sequence[str] = (),
        unique: bool = False,
        upgrade_chance: float = 0.25,
        exclude_cards: Sequence[str] = (),
        exclude_targets: Sequence[str] = ("AnyAlly", "AllAllies"),
        relics: Sequence[str] | None = None,
        starter_relic: bool = True,
        extra_relics: Range = (1, 3),
        relic_weights: Mapping[str, float] | None = None,
        exclude_relics: Sequence[str] = (),
        potions: Sequence[str] | None = None,
        potion_count: Range = (0, 2),
        potion_weights: Mapping[str, float] | None = None,
        potion_slots: int = 3,
        max_hp: int | None = None,
        hp_fraction: FRange = 1.0,
        ascension: int = 0,
        fast_mode: str = "instant",
        max_steps: int = 400,
        damage_scale: float = 10.0,
        win_bonus: float = 10.0,
        loss_penalty: float = 5.0,
        hp_scale: float = 2.0,
    ):
        self.character, self.boss, self.acts = character, boss, list(acts) if acts else None
        self.deck = list(deck) if deck is not None else None
        self.deck_size, self.starter_cards = deck_size, starter_cards
        self.rarity_weights = dict(rarity_weights or {"Common": 0.55, "Uncommon": 0.35, "Rare": 0.10})
        self.colorless, self.extra_pools, self.unique = colorless, tuple(extra_pools), unique
        self.upgrade_chance = float(upgrade_chance)
        self.exclude_cards, self.exclude_targets = set(exclude_cards), set(exclude_targets)
        self.relics = list(relics) if relics is not None else None
        self.starter_relic, self.extra_relics = starter_relic, extra_relics
        self.relic_weights = dict(relic_weights or {"Common": 0.5, "Uncommon": 0.33, "Rare": 0.17})
        self.exclude_relics = set(exclude_relics)
        self.potions = list(potions) if potions is not None else None
        self.potion_count, self.potion_slots = potion_count, potion_slots
        self.potion_weights = dict(potion_weights or {"Common": 0.65, "Uncommon": 0.25, "Rare": 0.10})
        self.max_hp, self.hp_fraction, self.ascension = max_hp, hp_fraction, ascension
        if fast_mode not in ("normal", "fast", "instant"):
            raise ValueError("fast_mode must be normal, fast or instant")
        self.fast_mode = fast_mode
        self.max_steps = int(max_steps)
        self.damage_scale, self.win_bonus = float(damage_scale), float(win_bonus)
        self.loss_penalty, self.hp_scale = float(loss_penalty), float(hp_scale)
        self.fight: Fight | None = None

    # ---- start -------------------------------------------------------------------------

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        self.fight = make_fight(seed or 0, self)
        return asdict(self.fight)

    def begin(self, initial: ResetResult) -> None:
        state = initial.observation["state"]
        self.best = self._damage_fraction(state)
        self.last_hp = int(state["hp"])

    # ---- observation -------------------------------------------------------------------

    @staticmethod
    def _damage_fraction(state: Mapping[str, Any]) -> float:
        total = int(state["enemy_max_hp"])
        left = int(state["enemy_hp"])
        return 0.0 if total <= 0 else min(1.0, max(0.0, 1.0 - left / total))

    def describe(self, state: Mapping[str, Any]) -> str:
        fight = self.fight
        goal = f"Goal: defeat {catalog.pretty(fight.encounter)}." if fight else "Goal: defeat the boss."
        done = f" Enemy HP removed: {100 * self._damage_fraction(state):.0f}%."
        text = f"{goal}{done}\n{state['summary']}"
        return text[:4096]

    def legal_actions(self, observation: Mapping[str, Any]) -> dict[str, tuple[dict[str, int], str]]:
        """Every decision a player could make now, each one click (or a card drag onto a target)."""

        state = observation["state"]
        phase = int(state["phase"])
        moves: dict[str, tuple[dict[str, int], str]] = {}
        if phase == PHASE_PLAY:
            enemies = np.asarray(state["enemies"])
            targets = [i for i in range(int(state["enemy_count"])) if enemies[i][4] == 1]
            hand = np.asarray(state["hand"])
            for i in range(int(state["hand_count"])):
                card_id, cost, _, upgrades, playable, target, _ = (int(v) for v in hand[i])
                if not playable:
                    continue
                name = catalog.pretty(catalog.name_of("cards", card_id)) + ("+" * upgrades)
                cost_text = "X" if cost < 0 else str(cost)
                if target == TARGET_ANY_ENEMY:
                    for t in targets:
                        enemy = catalog.pretty(catalog.name_of("monsters", int(enemies[t][0])))
                        moves[f"play_{i}_at_{t}"] = (
                            {"kind": PLAY, "index": i, "target": t},
                            f"play {name} ({cost_text} energy) on enemy {t} {enemy}",
                        )
                else:
                    moves[f"play_{i}"] = ({"kind": PLAY, "index": i, "target": 0}, f"play {name} ({cost_text} energy)")
            potions = np.asarray(state["potions"])
            for i in range(int(state["potion_slots"])):
                potion_id, usable, needs_target = (int(v) for v in potions[i])
                if not potion_id or not usable:
                    continue
                name = catalog.pretty(catalog.name_of("potions", potion_id))
                if needs_target:
                    for t in targets:
                        moves[f"potion_{i}_at_{t}"] = ({"kind": POTION, "index": i, "target": t}, f"drink {name} on enemy {t}")
                else:
                    moves[f"potion_{i}"] = ({"kind": POTION, "index": i, "target": 0}, f"drink {name}")
            moves["end_turn"] = ({"kind": END_TURN, "index": 0, "target": 0}, "end your turn")
        elif phase == PHASE_CHOICE:
            choice = np.asarray(state["choice"])
            low, high, chosen = int(state["choice_min"]), int(state["choice_max"]), int(state["choice_selected"])
            for i in range(int(state["choice_count"])):
                name = catalog.pretty(catalog.name_of("cards", int(choice[i][0])))
                verb = "unselect" if choice[i][2] else "pick"
                if choice[i][2] or chosen < high:
                    moves[f"choose_{i}"] = ({"kind": CHOOSE, "index": i, "target": 0}, f"{verb} {name}")
            if high > 1 and low <= chosen <= high:
                moves["confirm"] = ({"kind": CONFIRM, "index": 0, "target": 0}, f"confirm the {chosen} picked card(s)")
            if low == 0:
                moves["skip"] = ({"kind": SKIP, "index": 0, "target": 0}, "pick nothing")
        else:
            moves["wait"] = ({"kind": NOOP, "index": 0, "target": 0}, "wait")
        return moves

    # ---- reward ------------------------------------------------------------------------

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kinds = {event.kind for event in transition.events}
        won = bool(int(state["won"])) or "combat_won" in kinds
        lost = bool(int(state["lost"])) or "combat_lost" in kinds
        fraction = 1.0 if won else self._damage_fraction(state)
        gained = max(0.0, fraction - self.best)
        self.best = max(self.best, fraction)
        hp, max_hp = int(state["hp"]), max(1, int(state["max_hp"]))
        hp_lost = max(0, self.last_hp - hp) if not won else 0
        self.last_hp = hp
        return TaskResult(
            reward_terms={
                "damage": self.damage_scale * gained,
                "hp_lost": -self.hp_scale * hp_lost / max_hp,
                "win": self.win_bonus if won else 0.0,
                "loss": -self.loss_penalty if lost and not won else 0.0,
            },
            terminated=won or lost,
            reason="won" if won else ("lost" if lost else None),
            metrics={
                "enemy_hp": float(state["enemy_hp"]),
                "hp": float(hp),
                "round": float(state["round"]),
                "damage_fraction": float(self.best),
            },
            progress=1.0 if won else min(self.best, 0.99),
            success=won,
        )


TASKS = {"boss_fight": BossFight}
