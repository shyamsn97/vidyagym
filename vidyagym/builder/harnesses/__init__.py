"""Pluggable coding-agent harnesses and versioned skill bundles."""

from .base import (
    BEGIN,
    BRIEFING,
    END,
    HANDS_OFF,
    INTERACTIVE,
    MANIFEST_FILE,
    AgentHarness,
    BaseHarness,
    RunSpec,
    SkillBundle,
    SkillSpec,
    briefing,
    default_skill_bundle,
    write_agents_section,
)
from .claude import ClaudeCodeHarness
from .codex import CodexHarness
from .cursor import CursorHarness
from .pi import PiHarness
from .registry import (
    BUILTINS,
    ENTRY_POINT_GROUP,
    HarnessNotFound,
    detect_harnesses,
    get_harness,
    list_harnesses,
    resolve_harnesses,
)

__all__ = [
    "AgentHarness",
    "BEGIN",
    "BRIEFING",
    "BUILTINS",
    "BaseHarness",
    "ClaudeCodeHarness",
    "CodexHarness",
    "CursorHarness",
    "END",
    "ENTRY_POINT_GROUP",
    "HANDS_OFF",
    "HarnessNotFound",
    "INTERACTIVE",
    "MANIFEST_FILE",
    "PiHarness",
    "RunSpec",
    "SkillBundle",
    "SkillSpec",
    "briefing",
    "default_skill_bundle",
    "detect_harnesses",
    "get_harness",
    "list_harnesses",
    "resolve_harnesses",
    "write_agents_section",
]
