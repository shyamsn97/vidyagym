"""Stable public API."""

from __future__ import annotations

import os
from typing import Any

import gymnasium as gym

from vidyagym.registry import get_plugin
from vidyagym.runtime import VidyaEnv
from vidyagym.runtime.actions import ActionConfig, resolve_actions
from vidyagym.runtime.env import ObsMode
from vidyagym.runtime.timing import Timing, TimingError, resolve_timing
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
    timing: Timing | dict[str, Any] | str | None = None,
    actions: ActionConfig | dict[str, Any] | bool | None = None,
    task_kwargs: dict[str, Any] | None = None,
    record: bool | str | os.PathLike[str] = True,
    record_pixels: bool = False,
    **options: Any,
) -> gym.Env:
    """Create an environment: `make("minecraft/parkour")` or `make("minecraft", task="parkour")`.

    `timing` is a `Timing`, a dict of `Timing` fields, or a profile name (`"slow-host"`); it
    overrides the package's `timing:` and this host's `~/.vidyagym/timing.yaml`.
    `actions` sets how continuous actions are discretized: an `ActionConfig`, a dict of its
    fields (for example `{"bins": 7, "axes": {"yaw": {"bins": 15}}}`), or `False` to keep
    them continuous; it overrides the package's `actions:`.
    `task_kwargs` are task parameters (for example `{"gaps": (2, 4)}`), passed to the task
    class. `record` saves every episode through `vidyagym.wrappers.Record`: `True` to
    `~/.vidyagym/runs/<id>-<task>/`, a directory, or `False` for none; `record_pixels` keeps
    the frames too. The `VidyaEnv` is `env.unwrapped`. Extra keyword arguments are passed to the adapter as `config.options`, for example
    `frame="640x360"` (observation size) and `window="1920x1080"` (game window size).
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

    resolved = resolve_timing(adapter_id, descriptor.timing, timing)
    config = AdapterConfig(
        game=adapter_id,
        task=task,
        render_mode=render_mode,
        timing=resolved.timing.to_dict(),
        options=options,
    )
    adapter = plugin.create_adapter(config)
    if resolved.timing.fps_cap is not None and not getattr(adapter, "supports_fps_cap", False):
        adapter.close()
        raise TimingError(
            f"fps_cap={resolved.timing.fps_cap:g}: adapter {adapter_id!r} cannot cap the "
            "game's frame rate"
        )
    try:
        action_config = resolve_actions(descriptor.actions, actions)
        env = VidyaEnv(
            adapter,
            plugin.create_task(task, **(task_kwargs or {})),
            config,
            obs_mode=obs_mode,
            capabilities=descriptor.capabilities,
            timing=resolved.timing,
            timing_sources=resolved.sources,
            actions=action_config,
        )
    except Exception:
        adapter.close()
        raise
    if record is False:
        return env
    from vidyagym.wrappers import Record, history_dir

    environment = f"{adapter_id}/{task}"
    return Record(
        env,
        history_dir(environment) if record is True else record,
        environment=environment,
        options=options,
        task_kwargs=task_kwargs,
        pixels=record_pixels,
        recorded_by="vidyagym make",
    )
