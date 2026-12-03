"""Balatro ids and names, dumped from the game by the bridge's `catalog` command (catalog.json).

Ids in the observation are 1 + the rank of the key in each sorted table (0 = empty): `centers`
(jokers, consumables, vouchers, boosters, decks, enhancements), `blinds` and `tags`.
Regenerate after a game update with `vidyagym bridge send balatro '{"cmd": "catalog"}'`.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

PATH = Path(__file__).with_name("catalog.json")


@cache
def data() -> dict[str, Any]:
    return json.loads(PATH.read_text())


def game_version() -> str:
    return data()["game_version"]


@cache
def centers() -> dict[str, dict[str, Any]]:
    return {c["key"]: c for c in data()["centers"]}


@cache
def blinds() -> dict[str, dict[str, Any]]:
    return {b["key"]: b for b in data()["blinds"]}


@cache
def tags() -> dict[str, dict[str, Any]]:
    return {t["key"]: t for t in data()["tags"]}


def stakes() -> list[dict[str, Any]]:
    return list(data()["stakes"])


def hands() -> list[str]:
    return list(data()["hands"])


def of_set(*sets: str) -> dict[str, dict[str, Any]]:
    return {k: c for k, c in centers().items() if c["set"] in sets}


def key_of(table: str, ident: int) -> str | None:
    """The key behind an observation id (0 = none)."""

    items = data()[table]
    return items[ident - 1]["key"] if 0 < ident <= len(items) else None


def name_of(table: str, ident: int) -> str:
    items = data()[table]
    return items[ident - 1]["name"] if 0 < ident <= len(items) else "-"


def resolve(value: str, table: dict[str, dict[str, Any]], what: str) -> str:
    """A key from a key, a display name, or a short name ('red' -> 'b_red'), case-insensitive."""

    if value in table:
        return value
    low = value.lower().replace(" ", "_")
    for key, item in table.items():
        short = key.split("_", 1)[1] if "_" in key else key
        name = str(item.get("name", "")).lower().replace(" ", "_")
        if low in (key.lower(), short.lower(), name, name.removeprefix("the_")):
            return key
    raise ValueError(f"unknown {what} {value!r}; known: {sorted(table)}")
