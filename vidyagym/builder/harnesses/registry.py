"""Built-in and entry-point harness discovery (`vidyagym.harnesses`)."""

from __future__ import annotations

from importlib import metadata

from .base import AgentHarness
from .claude import ClaudeCodeHarness
from .codex import CodexHarness
from .cursor import CursorHarness
from .pi import PiHarness

ENTRY_POINT_GROUP = "vidyagym.harnesses"

BUILTINS: dict[str, AgentHarness] = {
    "claude": ClaudeCodeHarness(),
    "codex": CodexHarness(),
    "pi": PiHarness(),
    "cursor": CursorHarness(),
}


class HarnessNotFound(KeyError):
    pass


def _all_harnesses() -> dict[str, AgentHarness]:
    harnesses: dict[str, AgentHarness] = dict(BUILTINS)
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        loaded = ep.load()
        instance = loaded() if isinstance(loaded, type) else loaded
        harnesses[instance.name] = instance
    return harnesses


def list_harnesses() -> list[AgentHarness]:
    return list(_all_harnesses().values())


def get_harness(name: str) -> AgentHarness:
    harnesses = _all_harnesses()
    key = name.strip().lower()
    if key not in harnesses:
        known = ", ".join(sorted(harnesses))
        raise HarnessNotFound(f"unknown harness {name!r}; available: {known}")
    return harnesses[key]


def detect_harnesses() -> list[AgentHarness]:
    return [h for h in list_harnesses() if h.available()]


def resolve_harnesses(name: str | None = None) -> list[AgentHarness]:
    """Resolve one harness name, or `'all'` / `None` for the default multi-agent set."""

    if name is None or name.strip().lower() == "all":
        return list_harnesses()
    return [get_harness(name)]
