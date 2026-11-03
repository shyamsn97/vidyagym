"""Side-effect-free discovery of built-in and third-party adapter plugins."""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Iterable

from vidyagym.runtime import AdapterPlugin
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
    from vidyagym.adapters.dummy import DummyPlugin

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
    """The plugin for `adapter_id`; loads only its own entry point when one is named after it,
    so a broken package elsewhere does not get in the way."""

    for plugin in _builtins():
        if plugin.descriptor.id == adapter_id:
            return plugin
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        if entry_point.name == adapter_id:
            plugin = _coerce_plugin(entry_point.load())
            if plugin.descriptor.id == adapter_id:
                return plugin
    try:
        return plugins()[adapter_id]
    except KeyError as exc:
        available = ", ".join(sorted(plugins())) or "(none)"
        raise AdapterNotFound(
            f"unknown adapter {adapter_id!r}; available adapters: {available}"
        ) from exc


def descriptors() -> tuple[AdapterDescriptor, ...]:
    return tuple(
        plugin.descriptor
        for _, plugin in sorted(plugins().items(), key=lambda item: item[0])
    )
