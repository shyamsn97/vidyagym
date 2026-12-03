"""Tasks: face an act boss with a deck. Everything is configurable through task kwargs.

Python owns all task data: the boss, character, deck, relics, potions, HP and ascension are drawn
(deterministically per seed) here and sent to the bridge through `reset_options`. The bridge builds
exactly that fight and reports facts (state + `combat_won` / `combat_lost` events).

    env = vidyagym.make("sts2/boss")                                   # random boss, random deck
    env = vidyagym.make("sts2/boss", task_kwargs={"boss": "QUEEN_BOSS", "character": "SILENT",
                                                  "extra_cards": 12, "upgrade_prob": 0.3})
    env = vidyagym.make("sts2/boss", task_kwargs={"deck": ["BASH", {"id": "STRIKE_IRONCLAD", "upgrades": 1}]})
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from vidyagym import ResetResult, TaskResult, Transition

CATALOG = json.loads((Path(__file__).with_name("catalog.json")).read_text())
BOSSES = {b["id"]: b for b in CATALOG["bosses"]}
CHARACTERS = CATALOG["characters"]
CARDS = {c["id"]: c for c in CATALOG["cards"]}
RELICS = {r["id"]: r for r in CATALOG["relics"]}
POTIONS = {p["id"]: p for p in CATALOG["potions"]}

# state["phase"] values reported by the bridge
LOADING, YOUR_TURN, RESOLVING, CHOICE, WON, LOST = range(6)

PLAYABLE_RARITIES = ("Basic", "Common", "Uncommon", "Rare")
WIN_REWARD = 10.0
SHAPING_CAP = 5.0  # total damage/HP shaping per episode stays well below a win


@dataclass(frozen=True)
class Fight:
    """Everything the bridge needs to build the start state."""

    character: str
    encounter: str
    act: str
    deck: list[dict[str, Any]]
    relics: list[str]
    potions: list[str]
    potion_slots: int
    max_hp: int
    hp: int
    ascension: int
    seed: int
    fast_mode: str = "instant"


def _as_list(value: str | Sequence[str] | None) -> list[str] | None:
    if value is None:
        return None
    return [value] if isinstance(value, str) else list(value)


def _norm_card(entry: str | dict[str, Any]) -> dict[str, Any]:
    card = {"id": entry, "upgrades": 0} if isinstance(entry, str) else dict(entry)
    if card.get("id") not in CARDS:
        raise ValueError(f"unknown card {card.get('id')!r}")
    ups = int(card.get("upgrades", 0))
    if not 0 <= ups <= CARDS[card["id"]]["max_upgrade"]:
        raise ValueError(f"card {card['id']} takes 0..{CARDS[card['id']]['max_upgrade']} upgrades")
    return {"id": card["id"], "upgrades": ups}


class Boss:
    """Beat a boss. All arguments are optional; omitted ones are drawn at random from the seed.

    boss / character: an id, or a list of ids to draw from (default: all 12 bosses / 6 characters).
    deck: explicit list of card ids or {"id", "upgrades"}; overrides the random draw.
    keep_starter: random decks start from the character's starting deck.
    extra_cards: number of random cards added to the starting deck (or the whole deck size when
        keep_starter is False); rarities / include_colorless / upgrade_prob shape the draw.
    relics: explicit relic ids (default: the character's starting relics); extra_relics adds random ones.
    potions: explicit potion ids; random_potions draws that many; potion_slots sets the slots.
    hp: starting and max HP (default: the character's starting HP x hp_scale, hp_scale defaults to 2.0).
    """

    id = "boss"
    max_steps = 400

    def __init__(
        self,
        boss: str | Sequence[str] | None = None,
        character: str | Sequence[str] | None = None,
        deck: Sequence[str | dict[str, Any]] | None = None,
        keep_starter: bool = True,
        extra_cards: int = 10,
        rarities: Sequence[str] = ("Common", "Uncommon", "Rare"),
        include_colorless: bool = False,
        upgrade_prob: float = 0.0,
        relics: Sequence[str] | None = None,
        extra_relics: int = 0,
        potions: Sequence[str] | None = None,
        random_potions: int = 0,
        potion_slots: int = 3,
        hp: int | None = None,
        hp_scale: float = 2.0,
        ascension: int = 0,
        fast_mode: str = "instant",
        max_steps: int | None = None,
        win_reward: float = WIN_REWARD,
    ):
        self.boss_choices = _as_list(boss) or sorted(BOSSES)
        self.character_choices = _as_list(character) or sorted(CHARACTERS)
        for b in self.boss_choices:
            if b not in BOSSES:
                raise ValueError(f"unknown boss {b!r}; choose from {sorted(BOSSES)}")
        for c in self.character_choices:
            if c not in CHARACTERS:
                raise ValueError(f"unknown character {c!r}; choose from {sorted(CHARACTERS)}")
        self.deck_spec = [_norm_card(c) for c in deck] if deck is not None else None
        self.keep_starter = keep_starter
        self.extra_cards = extra_cards
        self.rarities = tuple(rarities)
        self.include_colorless = include_colorless
        self.upgrade_prob = upgrade_prob
        self.relics_spec = list(relics) if relics is not None else None
        for r in self.relics_spec or []:
            if r not in RELICS:
                raise ValueError(f"unknown relic {r!r}")
        self.extra_relics = extra_relics
        self.potions_spec = list(potions) if potions is not None else None
        for p in self.potions_spec or []:
            if p not in POTIONS:
                raise ValueError(f"unknown potion {p!r}")
        self.random_potions = random_potions
        self.potion_slots = potion_slots
        self.hp_spec, self.hp_scale = hp, hp_scale
        self.ascension = ascension
        self.fast_mode = fast_mode
        if max_steps is not None:
            self.max_steps = max_steps
        self.win_reward = win_reward
        self.fight: Fight | None = None
        self.best_progress = 0.0
        self.best_hp_frac = 1.0

    # ------------------------------------------------------------------ start state

    def make_fight(self, seed: int) -> Fight:
        rng = random.Random(seed)
        boss = BOSSES[rng.choice(self.boss_choices)]
        char_id = rng.choice(self.character_choices)
        char = CHARACTERS[char_id]
        if self.deck_spec is not None:
            deck = list(self.deck_spec)
        else:
            deck = [{"id": c, "upgrades": 0} for c in char["starting_deck"]] if self.keep_starter else []
            pools = {char["card_pool"]} | ({"COLORLESS_CARD_POOL"} if self.include_colorless else set())
            candidates = sorted(
                c["id"]
                for c in CATALOG["cards"]
                if c["pool"] in pools
                and c["rarity"] in self.rarities
                and c["type"] in ("Attack", "Skill", "Power")
                and c["target"] not in ("AnyAlly", "AllAllies")
            )
            for _ in range(self.extra_cards):
                cid = rng.choice(candidates)
                ups = CARDS[cid]["max_upgrade"] if rng.random() < self.upgrade_prob else 0
                deck.append({"id": cid, "upgrades": min(ups, 1)})
            if not deck:
                raise ValueError("the deck is empty")
        relics = list(self.relics_spec) if self.relics_spec is not None else list(char["starting_relics"])
        relic_pool = sorted(
            r["id"] for r in CATALOG["relics"]
            if r["pool"] in ("SHARED_RELIC_POOL", char["relic_pool"]) and r["id"] not in relics
        )
        relics += rng.sample(relic_pool, min(self.extra_relics, len(relic_pool)))
        if self.potions_spec is not None:
            potions = list(self.potions_spec)
        else:
            pot_pool = sorted(
                p["id"] for p in CATALOG["potions"]
                if p["pool"] in ("SHARED_POTION_POOL", char_id + "_POTION_POOL") and p["usage"] != "Automatic"
            )
            potions = rng.sample(pot_pool, min(self.random_potions, len(pot_pool)))
        slots = max(self.potion_slots, len(potions))
        base_hp = self.hp_spec if self.hp_spec is not None else round(char["starting_hp"] * self.hp_scale)
        return Fight(
            character=char_id, encounter=boss["id"], act=boss["act"], deck=deck, relics=relics,
            potions=potions, potion_slots=slots, max_hp=int(base_hp), hp=int(base_hp),
            ascension=self.ascension, seed=int(seed), fast_mode=self.fast_mode,
        )

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        self.fight = self.make_fight(seed or 0)
        return asdict(self.fight)

    def start_matches(self, state: Any) -> bool | str:
        if int(state["phase"]) != YOUR_TURN:
            return f"fight not ready: phase={int(state['phase'])}"
        if int(state["enemy_count"]) < 1:
            return "no enemies spawned"
        if int(state["hand_count"]) < 1:
            return "empty hand"
        if int(state["hp"]) <= 0:
            return "player dead at start"
        return True

    def begin(self, initial: ResetResult) -> None:
        self.best_progress = self._progress(initial.observation["state"])
        self.best_hp_frac = 1.0

    # ------------------------------------------------------------------ text

    def describe(self, state: Any) -> str:
        f = self.fight
        head = f"{f.character} vs {f.encounter}" if f else "boss fight"
        phase = ["loading", "your turn", "resolving", "card choice", "WON", "LOST"][int(state["phase"])]
        line = (
            f"{head}; round {int(state['round'])} ({phase}). HP {int(state['hp'])}/{int(state['max_hp'])}, "
            f"block {int(state['block'])}, energy {int(state['energy'])}/{int(state['max_energy'])}. "
            f"Enemy HP {int(state['enemy_hp'])}/{int(state['enemy_max_hp'])}. "
            f"Hand {int(state['hand_count'])}, draw {int(state['draw_count'])}, discard {int(state['discard_count'])}."
        )
        summary = str(state.get("summary", "") or "")
        text = line + " " + summary
        return "".join(ch if 32 <= ord(ch) < 127 else " " for ch in text)[:4000]

    # ------------------------------------------------------------------ actions

    def legal_actions(self, observation: Any) -> dict[str, tuple[dict[str, int], str]]:
        s = observation["state"]
        phase = int(s["phase"])
        moves: dict[str, tuple[dict[str, int], str]] = {}
        if phase == YOUR_TURN:
            enemies = [i for i, e in enumerate(s["enemies"]) if int(e[2]) > 0 and int(e[4]) and int(e[1]) > 0]
            for i, c in enumerate(s["hand"]):
                if int(c[0]) == 0 or not int(c[4]):
                    continue
                if int(c[5]) == 2:  # AnyEnemy
                    for t in enemies:
                        moves[f"play{i}@{t}"] = (_act(1, i, t), f"play hand card {i} on enemy {t}")
                else:
                    moves[f"play{i}"] = (_act(1, i, 0), f"play hand card {i}")
            for i, p in enumerate(s["potions"]):
                if int(p[0]) == 0 or not int(p[1]):
                    continue
                if int(p[2]):
                    for t in enemies:
                        moves[f"potion{i}@{t}"] = (_act(3, i, t), f"use potion {i} on enemy {t}")
                else:
                    moves[f"potion{i}"] = (_act(3, i, 0), f"use potion {i}")
            moves["end_turn"] = (_act(2, 0, 0), "end turn")
        elif phase == CHOICE:
            for i in range(int(s["choice_count"])):
                moves[f"choose{i}"] = (_act(4, i, 0), f"choose option {i}")
            if int(s["choice_selected"]) >= int(s["choice_min"]) and int(s["choice_max"]) > 1:
                moves["confirm"] = (_act(5, 0, 0), "confirm choice")
            if int(s["choice_min"]) == 0:
                moves["skip"] = (_act(6, 0, 0), "skip choice")
        if not moves:
            moves["noop"] = (_act(0, 0, 0), "wait")
        return moves

    # ------------------------------------------------------------------ reward

    @staticmethod
    def _progress(state: Any) -> float:
        mx = float(state["enemy_max_hp"])
        return 0.0 if mx <= 0 else min(1.0, max(0.0, 1.0 - float(state["enemy_hp"]) / mx))

    def evaluate(self, transition: Transition) -> TaskResult:
        s = transition.observation["state"]
        kinds = {e.kind for e in transition.events}
        won = "combat_won" in kinds or int(s["won"]) == 1
        lost = ("combat_lost" in kinds or int(s["lost"]) == 1) and not won
        prog = 1.0 if won else self._progress(s)
        gained = max(0.0, prog - self.best_progress)
        self.best_progress = max(self.best_progress, prog)
        mx = max(1.0, float(s["max_hp"]))
        hp_frac = float(s["hp"]) / mx
        hp_lost = max(0.0, self.best_hp_frac - hp_frac)
        self.best_hp_frac = min(self.best_hp_frac, hp_frac)
        # damage shaping totals <= 4.0, HP-loss penalty totals <= 1.0 (so shaping < win reward)
        terms = {
            "damage": 4.0 * gained,
            "hp_loss": -1.0 * hp_lost,
            "success": self.win_reward if won else 0.0,
            "failure": -1.0 if lost else 0.0,
            "step": -0.001,
        }
        return TaskResult(
            reward_terms=terms,
            terminated=won or lost,
            reason="success" if won else ("failure" if lost else None),
            metrics={"enemy_hp": float(s["enemy_hp"]), "hp": float(s["hp"]), "round": float(s["round"])},
            progress=1.0 if won else min(prog, 0.99),
            success=won,
        )


def _act(kind: int, index: int, target: int) -> dict[str, int]:
    return {"kind": kind, "index": index, "target": target}


TASKS = {"boss": Boss}
