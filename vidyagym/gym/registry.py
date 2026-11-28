"""Adapter discovery and task selection."""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Iterable

from vidyagym.gym.contracts import AdapterPlugin
from vidyagym.schemas import AdapterDescriptor, CORE_PROTOCOL_VERSION

ENTRY_POINT_GROUP = "vidyagym.adapters"


class AdapterNotFound(LookupError):
    pass


class IncompatibleAdapter(RuntimeError):
    pass


def _coerce_plugin(value: Any) -> AdapterPlugin:
    plugin = value() if isinstance(value, type) else value
    if (
        not hasattr(plugin, "descriptor")
        or not callable(getattr(plugin, "create_adapter", None))
        or not callable(getattr(plugin, "create_task", None))
    ):
        raise TypeError(
            "adapter entry point must provide descriptor, create_adapter(), and create_task()"
        )
    if plugin.descriptor.protocol_version != CORE_PROTOCOL_VERSION:
        raise IncompatibleAdapter(
            f"adapter {plugin.descriptor.id!r} uses protocol "
            f"{plugin.descriptor.protocol_version!r}; core supports {CORE_PROTOCOL_VERSION!r}"
        )
    return plugin


def _builtins() -> Iterable[AdapterPlugin]:
    from vidyagym.gym.adapters import DummyPlugin

    yield DummyPlugin()


def plugins() -> dict[str, AdapterPlugin]:
    found: dict[str, AdapterPlugin] = {}
    sources: dict[str, str] = {}
    for plugin in _builtins():
        found[plugin.descriptor.id] = plugin
        sources[plugin.descriptor.id] = "built-in"
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        plugin = _coerce_plugin(entry_point.load())
        adapter_id = plugin.descriptor.id
        if adapter_id in found:
            raise RuntimeError(
                f"duplicate adapter id {adapter_id!r}: {sources[adapter_id]} and "
                f"entry point {entry_point.name!r}"
            )
        found[adapter_id] = plugin
        sources[adapter_id] = f"entry point {entry_point.name!r}"
    return found


def get_plugin(adapter_id: str) -> AdapterPlugin:
    """Load one adapter without letting an unrelated broken entry point block it."""
    available: set[str] = set()
    for plugin in _builtins():
        available.add(plugin.descriptor.id)
        if plugin.descriptor.id == adapter_id:
            return plugin
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        if entry_point.name == adapter_id:
            plugin = _coerce_plugin(entry_point.load())
            if plugin.descriptor.id == adapter_id:
                return plugin
            available.add(plugin.descriptor.id)
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        if entry_point.name == adapter_id:
            continue
        try:
            plugin = _coerce_plugin(entry_point.load())
        except Exception:
            continue
        available.add(plugin.descriptor.id)
        if plugin.descriptor.id == adapter_id:
            return plugin
    names = ", ".join(sorted(available)) or "(none)"
    raise AdapterNotFound(
        f"unknown adapter {adapter_id!r}; available adapters: {names}"
    )


def descriptors() -> tuple[AdapterDescriptor, ...]:
    return tuple(
        plugin.descriptor
        for _, plugin in sorted(plugins().items(), key=lambda item: item[0])
    )


def resolve_task(plugin: Any, requested: str | None = None) -> str:
    """Resolve a requested task, rejecting ambiguous or unknown choices."""

    descriptor = plugin.descriptor
    tasks = descriptor.tasks
    if requested is None:
        if len(tasks) != 1:
            raise ValueError(
                f"adapter {descriptor.id!r} provides tasks {sorted(tasks)}; pass task="
            )
        return next(iter(tasks))
    if requested not in tasks:
        raise ValueError(
            f"unknown task {requested!r} for adapter {descriptor.id!r}; "
            f"choose from {sorted(tasks)}"
        )
    return requested


__all__ = [
    "ENTRY_POINT_GROUP",
    "AdapterNotFound",
    "IncompatibleAdapter",
    "descriptors",
    "get_plugin",
    "plugins",
    "resolve_task",
]
