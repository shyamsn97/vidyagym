"""Stable public API."""

from __future__ import annotations

from typing import Any

from vidyagym.registry import get_plugin
from vidyagym.runtime import VidyaEnv
from vidyagym.runtime.env import ObsMode
from vidyagym.schemas import AdapterConfig


def split_env_id(game: str, task: str | None = None) -> tuple[str, str | None]:
    if "/" not in game:
        return game, task
    adapter_id, shorthand = game.split("/", 1)
    if task is not None and task != shorthand:
        raise ValueError(
            "task was provided both in game and as task= with different values"
        )
    return adapter_id, shorthand


def make(
    game: str,
    *,
    task: str | None = None,
    obs_mode: ObsMode = "both",
    render_mode: str | None = None,
    ticks_per_step: int = 1,
    task_kwargs: dict[str, Any] | None = None,
    **options: Any,
) -> VidyaEnv:
    """Create an environment: `make("minecraft/parkour")` or `make("minecraft", task="parkour")`.

    `task_kwargs` are task parameters (for example `{"gaps": (2, 4)}`), passed to the task
    class. Extra keyword arguments are passed to the adapter as `config.options`.
    """

    adapter_id, task = split_env_id(game, task)
    plugin = get_plugin(adapter_id)
    descriptor = plugin.descriptor
    if task is None:
        if len(descriptor.tasks) != 1:
            raise ValueError(
                f"adapter {adapter_id!r} provides tasks {sorted(descriptor.tasks)}; pass task="
            )
        task = next(iter(descriptor.tasks))
    if task not in descriptor.tasks:
        raise ValueError(
            f"adapter {adapter_id!r} does not provide task {task!r}; "
            f"available: {sorted(descriptor.tasks)}"
        )

    config = AdapterConfig(
        game=adapter_id,
        task=task,
        ticks_per_step=ticks_per_step,
        render_mode=render_mode,
        options=options,
    )
    return VidyaEnv(
        plugin.create_adapter(config),
        plugin.create_task(task, **(task_kwargs or {})),
        config,
        obs_mode=obs_mode,
        capabilities=descriptor.capabilities,
    )
