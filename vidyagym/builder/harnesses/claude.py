"""Claude Code agent harness."""

from __future__ import annotations

from pathlib import Path

from .base import BaseHarness, RunSpec, SkillBundle


class ClaudeCodeHarness(BaseHarness):
    name = "claude"
    binary = "claude"
    project_skill_dir = ".claude/skills"
    global_skill_dir = "~/.claude/skills"
    supports_resume = True

    def prepare_workspace(
        self,
        workspace: Path,
        bundle: SkillBundle,
        *,
        interactive: bool = False,
    ) -> list[Path]:
        written = super().prepare_workspace(workspace, bundle, interactive=interactive)
        claude_md = Path(workspace).expanduser().resolve() / "CLAUDE.md"
        if not claude_md.exists():
            claude_md.write_text("@AGENTS.md\n", encoding="utf-8")
            written.append(claude_md)
        return written

    def command(self, spec: RunSpec) -> list[str]:
        cmd = [self.binary or "claude"]
        if not spec.interactive:
            cmd += [
                "--dangerously-skip-permissions",
                "--output-format",
                "stream-json",
                "--verbose",
            ]
        if spec.resume_session_id:
            cmd += ["--resume", spec.resume_session_id]
        if spec.max_budget_usd is not None:
            cmd += ["--max-budget-usd", str(spec.max_budget_usd)]
        if spec.prompt:
            cmd += ["-p", spec.prompt] if not spec.interactive else [spec.prompt]
        return cmd
