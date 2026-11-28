"""Ids of the game's characters, bosses, cards, relics and potions (game v0.114.0).

`catalog.json` holds identifiers and numeric metadata only (no game text), dumped from the running
game by the bridge's `catalog` command:

    vidyagym bridge send sts2 '{"cmd": "catalog"}'

Observation ids are 1 + the rank of an id in the sorted id list of its kind (0 = empty slot), the
same rule the bridge uses (bridge/mod/Catalog.cs).
"""

import json
from functools import cache
from pathlib import Path
from typing import Any

PATH = Path(__file__).with_name("catalog.json")


@cache
def data() -> dict[str, Any]:
    return json.loads(PATH.read_text(encoding="utf-8"))


@cache
def _sorted_ids(kind: str) -> tuple[str, ...]:
    entries = data()[kind]
    ids = [e if isinstance(e, str) else e["id"] for e in entries]
    return tuple(sorted(set(ids)))


def name_of(kind: str, index: int) -> str:
    """The id behind an observation index (`kind`: cards, monsters, powers, potions, orbs)."""

    ids = _sorted_ids(kind)
    return ids[index - 1] if 0 < index <= len(ids) else ""


def index_of(kind: str, id_: str) -> int:
    ids = _sorted_ids(kind)
    try:
        return ids.index(id_) + 1
    except ValueError:
        return 0


def pretty(id_: str) -> str:
    """STRIKE_IRONCLAD -> Strike Ironclad."""

    return id_.replace("_", " ").title()


@cache
def characters() -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in data()["characters"]}


@cache
def cards() -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in data()["cards"]}


@cache
def relics() -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in data()["relics"]}


@cache
def potions() -> dict[str, dict[str, Any]]:
    return {p["id"]: p for p in data()["potions"]}


@cache
def bosses() -> dict[str, dict[str, Any]]:
    """Boss encounters by id, each with its act and monsters."""

    return {e["id"]: e for e in data()["encounters"] if e["room"] == "Boss"}


@cache
def encounters() -> dict[str, dict[str, Any]]:
    return {e["id"]: e for e in data()["encounters"]}
