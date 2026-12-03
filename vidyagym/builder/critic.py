"""Fresh-context visual & semantic critic with pure-numpy keyframe contact-sheet rendering.

Runs with zero builder session history (`fresh_session=True`) so it can catch semantic/visual
mismatches, wrong spawns, or reward shortcuts that deterministic qualification cannot see.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vidyagym.builder.prompts import PromptBuilder
from vidyagym.gym.rollout import write_png
from vidyagym.gym.traces.format import frames_path
from vidyagym.gym.traces.io import read_trace


@dataclass(frozen=True)
class CriticVerdict:
    approved: bool
    summary: str
    findings: tuple[str, ...] = ()
    contact_sheet: Path | None = None


def render_contact_sheet(
    package_dir: Path,
    output_path: Path,
    *,
    environment: str | None = None,
    max_frames: int = 8,
    cols: int = 4,
    pad: int = 4,
) -> Path | None:
    """Render evenly spaced RGB keyframes from the newest `evidence/runs/*.frames.npz` into a PNG grid.

    Uses only numpy + VidyaGym's stdlib PNG encoder (no Pillow dependency required).
    """
    runs_dir = package_dir / "evidence" / "runs"
    if not runs_dir.is_dir():
        return None

    archives = sorted(
        runs_dir.glob("*.frames.npz"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if environment:
        prefix = environment.replace("/", "-")
        matching = [p for p in archives if p.name.startswith(prefix)]
        if matching:
            archives = matching
    if not archives:
        return None

    archive_path = archives[0]
    stem = archive_path.name.removesuffix(".frames.npz")
    sibling = next(
        (
            cand
            for cand in (
                archive_path.with_name(f"{stem}.json"),
                archive_path.with_name(f"{stem}.jsonl"),
            )
            if cand.is_file()
        ),
        None,
    )

    ordered_keys: list[str] = []
    if sibling is not None:
        try:
            for line in read_trace(sibling):
                if isinstance(line, dict) and isinstance(line.get("frame"), str):
                    key = line["frame"]
                    if key not in ordered_keys:
                        ordered_keys.append(key)
        except Exception:
            ordered_keys = []

    frames: list[np.ndarray] = []
    try:
        with np.load(archive_path, allow_pickle=False) as data:
            available = list(data.files)
            keys = [k for k in ordered_keys if k in available] or available
            if not keys:
                return None
            if len(keys) > max_frames:
                indices = np.linspace(0, len(keys) - 1, max_frames, dtype=int)
                keys = [keys[int(i)] for i in indices]
            for key in keys:
                arr = np.asarray(data[key], dtype=np.uint8)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    frames.append(arr[:, :, :3])
    except Exception:
        return None

    if not frames:
        return None

    h, w, _ = frames[0].shape
    grid_cols = max(1, min(cols, len(frames)))
    grid_rows = math.ceil(len(frames) / grid_cols)
    canvas_h = grid_rows * h + (grid_rows + 1) * pad
    canvas_w = grid_cols * w + (grid_cols + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    for idx, frame in enumerate(frames):
        if frame.shape[:2] != (h, w):
            continue
        row, col = divmod(idx, grid_cols)
        y0 = pad + row * (h + pad)
        x0 = pad + col * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = frame

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return write_png(output_path, canvas)


def parse_critic_reply(reply: str | None) -> tuple[bool, tuple[str, ...]]:
    """Parse `VERDICT: APPROVE` / `VERDICT: REVISE` from the critic's response text."""
    text = (reply or "").strip()
    if not text:
        return True, ()
    upper = text.upper()
    approved = "VERDICT: REVISE" not in upper
    findings: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.upper().startswith("VERDICT:"):
            continue
        if stripped.startswith(("-", "*")) or (
            len(stripped) > 2 and stripped[0].isdigit() and stripped[1] in ".)"
        ):
            findings.append(stripped.lstrip("-*0123456789.) ").strip())
    if not approved and not findings:
        findings.append(text[:400])
    return approved, tuple(findings[:10])


class VisualCritic:
    """Zero-context visual + semantic reviewer for post-pass audits and repair-stall recovery."""

    def __init__(self, prompts: PromptBuilder | None = None) -> None:
        self.prompts = prompts or PromptBuilder()

    def build_prompt(
        self,
        goal: str,
        *,
        package_dir: Path,
        environment: str,
        output_dir: Path,
        allow_edits: bool = False,
    ) -> tuple[str, Path | None]:
        sheet_path = render_contact_sheet(
            package_dir,
            output_dir / f"contact-sheet-{environment.replace('/', '-')}.png",
            environment=environment,
        )
        if sheet_path is None:
            for candidate in (
                package_dir.parent / ".vidyagym" / "start_frame.png",
                Path("/tmp/vg_check_start.png"),
            ):
                if candidate.is_file():
                    sheet_path = candidate
                    break
        qual_summary = self._qualification_summary(package_dir, environment)
        prompt = self.prompts.for_critic(
            goal,
            package_dir=package_dir,
            environment=environment,
            contact_sheet=sheet_path,
            qual_summary=qual_summary,
            allow_edits=allow_edits,
        )
        return prompt, sheet_path

    @staticmethod
    def _qualification_summary(package_dir: Path, environment: str) -> str:
        task = environment.partition("/")[2]
        if not task:
            return "(no task specified)"
        qpath = package_dir / "evidence" / "qualification" / f"{task}.json"
        if not qpath.is_file():
            return "(no qualification report yet)"
        try:
            data: dict[str, Any] = json.loads(qpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "(unreadable qualification report)"
        checks = data.get("checks", [])
        passed = sum(1 for c in checks if c.get("status") == "passed")
        failed = [c.get("name") for c in checks if c.get("status") == "failed"]
        status = f"FAILED ({', '.join(failed)})" if failed else "PASSED"
        return f"{status} ({passed}/{len(checks)} checks passed)"


__all__ = [
    "CriticVerdict",
    "VisualCritic",
    "frames_path",
    "parse_critic_reply",
    "render_contact_sheet",
]
