"""OpenAI Codex CLI agent harness."""

from __future__ import annotations

from .base import BaseHarness, RunSpec


class CodexHarness(BaseHarness):
    name = "codex"
    binary = "codex"
    project_skill_dir = ".agents/skills"
    global_skill_dir = "~/.agents/skills"

    def command(self, spec: RunSpec) -> list[str]:
        cmd = [self.binary or "codex"]
        if spec.prompt:
            cmd += ["exec", spec.prompt] if not spec.interactive else [spec.prompt]
        return cmd
