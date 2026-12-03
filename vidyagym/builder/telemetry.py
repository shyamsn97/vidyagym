"""Unified JSONL stream/log parser for coding-agent harnesses.

Shared by `WorkspaceBuilder` (live log tail formatting) and `StagedBuildPipeline`
(post-run cost, summary, and session_id extraction).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunTelemetry:
    """Extracted telemetry from one coding-agent JSONL log file."""

    summary: str | None = None
    cost_usd: float | None = None
    session_id: str | None = None
    log_path: Path | None = None
    peak_context_tokens: int = 0


class AgentLogParser:
    """Parses and formats `stream-json` JSONL events emitted by agent harnesses."""

    @staticmethod
    def format_live_event(event: dict[str, Any]) -> list[str]:
        """Turn one harness `stream-json` event into concise human-readable lines."""
        etype = event.get("type")
        lines: list[str] = []
        if etype == "assistant":
            msg = event.get("message") or {}
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "tool_use":
                        name = str(block.get("name") or "tool")
                        inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                        if name == "Bash":
                            cmd = str(inp.get("command") or "").strip().splitlines()
                            summary = (cmd[0] if cmd else "")[:120]
                        elif "file_path" in inp:
                            summary = str(inp["file_path"])
                        elif "path" in inp:
                            summary = str(inp["path"])
                        elif "pattern" in inp:
                            summary = str(inp["pattern"])[:100]
                        else:
                            summary = json.dumps(inp, ensure_ascii=False)[:100] if inp else ""
                        lines.append(f"{name}: {summary}" if summary else name)
                    elif btype == "text":
                        text = str(block.get("text") or "").strip()
                        if text:
                            first = " ".join(text.splitlines()[0].split())[:160]
                            lines.append(f"agent: {first}")
        elif etype == "result":
            subtype = event.get("subtype") or ("error" if event.get("is_error") else "done")
            parts = [f"result: {subtype}"]
            if event.get("num_turns") is not None:
                parts.append(f"turns={event['num_turns']}")
            if event.get("total_cost_usd") is not None:
                parts.append(f"cost=${float(event['total_cost_usd']):.2f}")
            if event.get("duration_ms") is not None:
                parts.append(f"duration={float(event['duration_ms']) / 1000:.0f}s")
            lines.append(" ".join(parts))
        return lines

    @staticmethod
    def parse_file(log_path: Path | None, *, max_chars: int = 3000) -> RunTelemetry:
        """Extract summary, cost, and session_id from one JSONL run log."""
        if log_path is None or not log_path.is_file():
            return RunTelemetry()
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return RunTelemetry(log_path=log_path)

        result_summary: str | None = None
        fallback_summary: str | None = None
        total_cost: float | None = None
        summed_cost = 0.0
        saw_cost = False
        session_id: str | None = None
        peak_context_tokens = 0

        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if session_id is None:
                sid = event.get("session_id")
                if isinstance(sid, str) and sid.strip():
                    session_id = sid.strip()
            etype = event.get("type")
            if etype == "result":
                text = str(event.get("result") or "").strip()
                if text:
                    result_summary = text[:max_chars]
                if event.get("total_cost_usd") is not None:
                    try:
                        total_cost = float(event["total_cost_usd"])
                    except (TypeError, ValueError):
                        pass
                # Note: `result.usage` is cumulative across all turns, not single-turn context;
                # per-turn peak context is read from `assistant.message.usage` below.
            elif etype == "assistant":
                msg = event.get("message") or {}
                if isinstance(msg, dict):
                    usage = msg.get("usage")
                    if isinstance(usage, dict):
                        ctx = (
                            int(usage.get("input_tokens") or 0)
                            + int(usage.get("cache_creation_input_tokens") or 0)
                            + int(usage.get("cache_read_input_tokens") or 0)
                        )
                        peak_context_tokens = max(peak_context_tokens, ctx)
                    content = msg.get("content")
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                text = str(block.get("text") or "").strip()
                                if text:
                                    fallback_summary = text[:max_chars]
                if event.get("cost_usd") is not None:
                    try:
                        summed_cost += float(event["cost_usd"])
                        saw_cost = True
                    except (TypeError, ValueError):
                        pass

        cost = total_cost if total_cost is not None else (summed_cost if saw_cost else None)
        summary = result_summary or fallback_summary
        return RunTelemetry(
            summary=summary,
            cost_usd=cost,
            session_id=session_id,
            log_path=log_path,
            peak_context_tokens=peak_context_tokens,
        )

    @classmethod
    def latest_in_workspace(
        cls,
        workspace: Path,
        *,
        after_mtime: float = 0.0,
        max_chars: int = 3000,
    ) -> RunTelemetry:
        """Read telemetry from the newest harness JSONL log under `.vidyagym/build-runs/`."""
        runs_dir = workspace / ".vidyagym" / "build-runs"
        if not runs_dir.is_dir():
            return RunTelemetry()
        logs = sorted(
            (p for p in runs_dir.glob("*.jsonl") if p.stat().st_mtime >= after_mtime),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for log_path in logs:
            return cls.parse_file(log_path, max_chars=max_chars)
        return RunTelemetry()


def extract_run_telemetry(
    workspace: Path, *, after_mtime: float = 0.0, max_chars: int = 3000
) -> tuple[str | None, float | None, Path | None]:
    """Backwards-compatible tuple helper returning `(summary, cost_usd, log_path)`."""
    t = AgentLogParser.latest_in_workspace(
        workspace, after_mtime=after_mtime, max_chars=max_chars
    )
    return t.summary, t.cost_usd, t.log_path


def extract_run_session_id(log_path: Path | None) -> str | None:
    """Backwards-compatible helper extracting `session_id` from a JSONL log."""
    return AgentLogParser.parse_file(log_path).session_id


__all__ = [
    "AgentLogParser",
    "RunTelemetry",
    "extract_run_session_id",
    "extract_run_telemetry",
]
