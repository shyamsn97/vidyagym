"""The observation layout limits and the flat move table shared by plugin.py, tasks.py and teacher.py.

An action is {"move": n}: entry n of MOVES. Slots count from 0 at the left. The bridge
(bridge/mod/vidyagym_bridge.lua, MOVES) decodes n with the same table.
"""

from __future__ import annotations

# Layout limits; the bridge sends card rows of exactly these sizes.
MAX_HAND, MAX_JOKERS, MAX_CONSUMABLES = 24, 16, 8
MAX_SHOP, MAX_VOUCHERS, MAX_BOOSTERS, MAX_PACK, MAX_DECK, MAX_TAGS = 8, 4, 4, 8, 128, 16

MOVES: tuple[str, ...] = (
    "noop", "select_blind", "skip_blind", "reroll_boss", "play", "discard", "cash_out",
    "reroll", "end_shop", "skip_pack",
    *(f"toggle_{t}" for t in range(MAX_HAND)),
    *(f"use_{i}" for i in range(MAX_CONSUMABLES)),
    *(f"sell_joker_{i}" for i in range(MAX_JOKERS)),
    *(f"sell_consumable_{i}" for i in range(MAX_CONSUMABLES)),
    *(f"move_joker_{i}" for i in range(MAX_JOKERS - 1)),
    *(f"buy_{i}" for i in range(MAX_SHOP)),
    *(f"buy_and_use_{i}" for i in range(MAX_SHOP)),
    *(f"redeem_{i}" for i in range(MAX_VOUCHERS)),
    *(f"open_{i}" for i in range(MAX_BOOSTERS)),
    *(f"pick_{i}" for i in range(MAX_PACK)),
)
MOVE_INDEX = {name: i for i, name in enumerate(MOVES)}


def move(name: str) -> dict[str, int]:
    """The action for a named move, e.g. move("toggle_3") or move("play")."""

    return {"move": MOVE_INDEX[name]}
