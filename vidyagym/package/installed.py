"""Resolve one installed environment without launching it."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any

import gymnasium as gym

from vidyagym.gym.contracts import AdapterPlugin, GameAdapter, Task
from vidyagym.gym.registry import resolve_task
from vidyagym.schemas import AdapterConfig


@dataclass(frozen=True)
class InstalledEnvironment:
    id: str
    task_id: str
    plugin: AdapterPlugin
    adapter: GameAdapter
    task: Task
    manifest: Any | None

    @property
    def observation_space(self) -> gym.Space:
        return self.adapter.observation_space

    @property
    def action_space(self) -> gym.Space:
        return self.adapter.action_space

    @property
    def port(self) -> int | None:
        return getattr(self.manifest, "port", None)

    @property
    def capture(self) -> Any:
        return getattr(self.adapter, "capture_window", None)

    def close(self) -> None:
        self.adapter.close()


def resolve_installed_environment(
    adapter_id: str,
    task: str | None = None,
    *,
    timing: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> InstalledEnvironment:
    """Build the installed plugin's adapter/task metadata; never connect or launch."""

    plugin = importlib.import_module("vidyagym.gym.registry").get_plugin(adapter_id)
    task_id = resolve_task(plugin, task)
    adapter = plugin.create_adapter(
        AdapterConfig(
            game=adapter_id,
            task=task_id,
            timing=timing or {},
            options=options or {},
        )
    )
    return InstalledEnvironment(
        id=adapter_id,
        task_id=task_id,
        plugin=plugin,
        adapter=adapter,
        task=plugin.create_task(task_id),
        manifest=getattr(plugin, "manifest", None) or getattr(adapter, "manifest", None),
    )


__all__ = ["InstalledEnvironment", "resolve_installed_environment"]
