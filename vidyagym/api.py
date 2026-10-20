"""Stable public API."""

from __future__ import annotations

from typing import Any

from vidyagym.registry import get_plugin
from vidyagym.runtime import VidyaEnv
from vidyagym.schemas import AdapterConfig


def make(
    game: str,
    *,
    task: str | None = None,
    observation_profile: str | None = None,
    action_profile: str | None = None,
    render_mode: str | None = None,
    ticks_per_step: int = 1,
    **options: Any,
) -> VidyaEnv:
    """Create a qualified adapter through the shared Gymnasium façade.

    `game` may be an adapter id (`"minecraft"`) or an adapter/task shorthand
    (`"minecraft/tree-to-crafting-table-v1"`).
    """

    if "/" in game:
        adapter_id, shorthand_task = game.split("/", 1)
        if task is not None and task != shorthand_task:
            raise ValueError(
                "task was provided both in game and as task= with different values"
            )
        task = shorthand_task
    else:
        adapter_id = game

    plugin = get_plugin(adapter_id)
    descriptor = plugin.descriptor
    if task is None:
        if len(descriptor.tasks) != 1:
            raise ValueError(
                f"adapter {adapter_id!r} provides tasks {descriptor.tasks}; pass task="
            )
        task = descriptor.tasks[0]
    if task not in descriptor.tasks:
        raise ValueError(
            f"adapter {adapter_id!r} does not provide task {task!r}; "
            f"available: {descriptor.tasks}"
        )
    if (
        observation_profile is not None
        and observation_profile not in descriptor.observation_profiles
    ):
        raise ValueError(
            f"unknown observation profile {observation_profile!r}; "
            f"available: {descriptor.observation_profiles}"
        )
    if action_profile is not None and action_profile not in descriptor.action_profiles:
        raise ValueError(
            f"unknown action profile {action_profile!r}; "
            f"available: {descriptor.action_profiles}"
        )

    config = AdapterConfig(
        game=adapter_id,
        task=task,
        observation_profile=observation_profile,
        action_profile=action_profile,
        render_mode=render_mode,
        options=options,
    )
    return VidyaEnv(
        plugin.create(config),
        config,
        ticks_per_step=ticks_per_step,
    )
