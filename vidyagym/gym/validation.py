"""Pure ordering rules shared by live environments, bridge checks, and saved traces."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from vidyagym.schemas import GameEvent

EVENT_TOLERANCE_S = 1.0
"""Slack for async game event delivery (console/HTTP/IPC streams) across step boundaries."""


class OrderingViolation(ValueError):
    """An epoch, action, or event does not follow the preceding observation."""


def validate_epoch(observed: int | None, expected: int | None) -> None:
    if observed is not None and expected is not None and observed != expected:
        raise OrderingViolation(
            f"observation epoch {observed} does not match reset epoch {expected}"
        )


def validate_action(observed: int | None, expected: int | None) -> None:
    if observed is not None and expected is not None and observed != expected:
        raise OrderingViolation(
            f"observation reports action_seq {observed}, but action {expected} was sent "
            "before it (stale observation)"
        )


def validate_next_action(observed: int | None, previous: int | None) -> int | None:
    if observed is not None and previous is not None and observed != previous + 1:
        raise OrderingViolation(f"action_seq {observed} after {previous}")
    return observed if observed is not None else previous


def validate_events(
    events: Iterable[GameEvent | Mapping[str, Any]],
    *,
    previous_seq: int = -1,
    epoch: int | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    tolerance: float = EVENT_TOLERANCE_S,
) -> int:
    """Validate event sequence, epoch, and optional time bounds; return the final sequence."""

    for event in events:
        get = event.get if isinstance(event, Mapping) else lambda key, default=None: getattr(
            event, key, default
        )
        seq = get("seq")
        if not isinstance(seq, int) or seq <= previous_seq:
            raise OrderingViolation(
                f"event sequence is not strictly increasing: {seq} after {previous_seq}"
            )
        event_epoch = get("epoch")
        if event_epoch is not None and epoch is not None and event_epoch != epoch:
            raise OrderingViolation(
                f"event {seq} belongs to epoch {event_epoch}, expected {epoch}"
            )
        at = get("t")
        if at is not None and t_start is not None and t_end is not None:
            if not t_start - tolerance < at <= t_end + tolerance:
                raise OrderingViolation(
                    f"event {seq} at {at:.3f}s is outside this step "
                    f"({t_start:.3f}s, {t_end:.3f}s]"
                )
        previous_seq = seq
    return previous_seq


__all__ = [
    "EVENT_TOLERANCE_S",
    "OrderingViolation",
    "validate_action",
    "validate_epoch",
    "validate_events",
    "validate_next_action",
]
