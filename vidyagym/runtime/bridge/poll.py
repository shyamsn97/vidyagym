"""Shared bridge polling for applied actions and ready states."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vidyagym.schemas import GameEvent


@dataclass(frozen=True)
class PollResult:
    replies: tuple[dict[str, Any], ...]
    events: tuple[GameEvent, ...]
    received_at: float

    @property
    def reply(self) -> dict[str, Any]:
        return self.replies[-1]


def observe_until_applied(
    observe: Callable[[], tuple[dict[str, Any], float]],
    seq: int,
    *,
    deadline: float,
    poll_s: float,
    require_ready: bool = False,
    events_from_reply: Callable[[dict[str, Any], float], tuple[GameEvent, ...]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> PollResult:
    """Poll raw observe replies until ``seq`` is applied and optionally ready."""

    replies: list[dict[str, Any]] = []
    events: list[GameEvent] = []
    while True:
        reply, received_at = observe()
        replies.append(reply)
        if events_from_reply is not None:
            events.extend(events_from_reply(reply, received_at))
        applied = reply.get("seq")
        if applied is not None and applied > seq:
            raise ValueError(f"observe reports seq {applied}, but only {seq} was sent")
        if applied == seq and (not require_ready or reply.get("ready") is True):
            return PollResult(tuple(replies), tuple(events), received_at)
        if clock() > deadline:
            state = (
                "the bridge never reported ready: true"
                if applied == seq and require_ready
                else f"the bridge still reports seq {applied!r}"
            )
            raise TimeoutError(state)
        sleep(poll_s)


__all__ = ["PollResult", "observe_until_applied"]
