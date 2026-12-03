"""Per-attempt feedback ledger for bounded repair and independent critic rounds.

Writes each failed gate or critic round to `.vidyagym/build-runs/<run_id>/attempt-NN-feedback.md`
and strips stale prior feedback blocks so restarted agents only act on the latest findings.
"""

from __future__ import annotations

from pathlib import Path

FEEDBACK_BEGIN = "\n\n<!-- vidyagym:attempt-feedback:begin -->\n"
FEEDBACK_END = "\n<!-- vidyagym:attempt-feedback:end -->\n"


class AttemptFeedbackStore:
    """Persists and injects clean, non-accumulating per-attempt feedback artifacts."""

    def __init__(self, workspace: Path, run_id: str) -> None:
        self.root = workspace / ".vidyagym" / "build-runs" / run_id

    def write(
        self,
        attempt: int,
        *,
        step_id: str,
        summary: str,
        diagnosis: str,
        failed_checks: tuple[str, ...] = (),
        critic_findings: tuple[str, ...] = (),
        contact_sheet: Path | None = None,
    ) -> Path:
        """Write `attempt-NN-feedback.md` for this repair/critic round."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"attempt-{attempt:02d}-feedback.md"
        sections = [
            f"# Attempt {attempt} Feedback (`{step_id}`)\n",
            f"**Summary:** {summary}\n",
        ]
        if failed_checks:
            sections.append(
                "**Failed checks:** " + ", ".join(f"`{name}`" for name in failed_checks) + "\n"
            )
        if diagnosis.strip():
            sections.append(f"## Deterministic Diagnosis\n\n{diagnosis.strip()}\n")
        if critic_findings:
            bullets = "\n".join(f"- {item}" for item in critic_findings)
            sections.append(f"## Independent Visual Critic Findings\n\n{bullets}\n")
        if contact_sheet is not None:
            sections.append(f"**Keyframe contact sheet:** `{contact_sheet}`\n")
        path.write_text("\n".join(sections), encoding="utf-8")
        return path

    def latest(self) -> Path | None:
        if not self.root.is_dir():
            return None
        files = sorted(self.root.glob("attempt-*-feedback.md"))
        return files[-1] if files else None

    @staticmethod
    def strip_feedback(prompt: str) -> str:
        """Remove any previously injected feedback block so stale rounds never accumulate."""
        start = prompt.find(FEEDBACK_BEGIN)
        if start < 0:
            return prompt
        end = prompt.find(FEEDBACK_END, start)
        if end < 0:
            return prompt
        return prompt[:start] + prompt[end + len(FEEDBACK_END) :]

    @classmethod
    def attach_feedback(cls, prompt: str, feedback_path: Path) -> str:
        """Replace any prior feedback block with the newest feedback file's contents."""
        clean = cls.strip_feedback(prompt)
        if not feedback_path.is_file():
            return clean
        body = feedback_path.read_text(encoding="utf-8", errors="replace").strip()
        if not body:
            return clean
        return (
            f"{clean}{FEEDBACK_BEGIN}"
            f"Latest attempt feedback (`{feedback_path.name}`):\n\n{body}"
            f"{FEEDBACK_END}"
        )


__all__ = ["AttemptFeedbackStore", "FEEDBACK_BEGIN", "FEEDBACK_END"]
