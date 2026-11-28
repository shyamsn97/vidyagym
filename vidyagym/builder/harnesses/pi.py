"""Pi coding-agent harness (https://github.com/badlogic/pi-mono)."""

from __future__ import annotations

from .base import BaseHarness, RunSpec


class PiHarness(BaseHarness):
    name = "pi"
    binary = "pi"
    project_skill_dir = ".pi/agent/skills"
    global_skill_dir = "~/.pi/agent/skills"

    def command(self, spec: RunSpec) -> list[str]:
        cmd = [self.binary or "pi"]
        if spec.prompt:
            cmd += ["-p", spec.prompt] if not spec.interactive else [spec.prompt]
        return cmd
