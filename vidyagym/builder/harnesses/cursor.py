"""Cursor IDE agent harness (uses .agents/skills and AGENTS.md)."""

from __future__ import annotations

from .base import BaseHarness


class CursorHarness(BaseHarness):
    name = "cursor"
    binary = None
    project_skill_dir = ".agents/skills"
    global_skill_dir = "~/.agents/skills"
