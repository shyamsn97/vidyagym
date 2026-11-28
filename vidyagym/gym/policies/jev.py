"""Jev policy: `SystemOnePolicy` backed by `TypeSafeBackend` (no DecisionWorld dependency)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from vidyagym.gym.policies.base import Policy
from vidyagym.gym.policies.systemone import INSTRUCTIONS, SystemOnePolicy, TypeSafeBackend


def jev(
    env: gym.Env,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: Any = None,
    instructions: str = INSTRUCTIONS,
    include_screen: bool = True,
) -> Policy:
    """Jev chooses actions from the screen and text via `typesafe_sdk.TypeSafeClient`."""

    backend = TypeSafeBackend(
        model=model, base_url=base_url, api_key=api_key, client=client
    )
    return SystemOnePolicy(
        env, backend, instructions=instructions, include_screen=include_screen
    )


__all__ = ["jev"]
