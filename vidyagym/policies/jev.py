"""Jev as a policy: each step, Jev picks one of the task's legal actions from the text observation.

Needs the task's `legal_actions(observation)` and DecisionWorld with the TypeSafe SDK:

    pip install -e ~/Code/jevgym[jev] --extra-index-url https://pypi.typesafe.ai/

`client` is any DecisionWorld structured-action client (`JevActionClient`, `OpenJevActionClient`,
or an SGLang one); the default is `JevActionClient(AsyncTypeSafeClient())`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import gymnasium as gym

from vidyagym.policies import Policy, legal_actions

INSTRUCTIONS = "Pick the move most likely to complete the task."


@dataclass(frozen=True)
class _Field:
    instructions: Any
    criteria: dict[str, Any]


def default_client() -> Any:
    try:
        from decisionworld import JevActionClient
        from typesafe_sdk import AsyncTypeSafeClient
    except ImportError as exc:
        raise RuntimeError(
            "the jev policy needs DecisionWorld and the TypeSafe SDK: pip install -e "
            "~/Code/jevgym[jev] --extra-index-url https://pypi.typesafe.ai/"
        ) from exc
    return JevActionClient(AsyncTypeSafeClient())


def jev(env: gym.Env, client: Any = None, instructions: str = INSTRUCTIONS) -> Policy:
    """Jev chooses among `legal_actions(observation)`, reading the observation's `text`."""

    client = client if client is not None else default_client()
    loop = asyncio.new_event_loop()
    """One loop for every call: the client's connections belong to the loop that opened them."""
    task = env.unwrapped.task
    if not callable(getattr(task, "legal_actions", None)):
        raise RuntimeError(
            f"task {task.id!r} declares no legal_actions(observation); Jev needs the moves listed"
        )

    def act(observation: Any) -> Any:
        moves = legal_actions(env, observation) or {}
        if not moves:
            raise RuntimeError("legal_actions returned no moves")
        if len(moves) == 1:
            return next(iter(moves.values()))[0]
        text = observation.get("text", "") if isinstance(observation, dict) else str(observation)
        result = loop.run_until_complete(
            client.choose(
                state=text,
                fields={
                    "action": _Field(
                        instructions=instructions,
                        criteria={move: description for move, (_, description) in moves.items()},
                    )
                },
            )
        )
        choice = str(result.choice["action"]).strip()
        if choice not in moves:
            raise RuntimeError(f"Jev chose {choice!r}, which is not a legal move")
        return moves[choice][0]

    return act


__all__ = ["jev"]
