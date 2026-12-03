#!/usr/bin/env python3
"""Generate divergences.md from per-lane TSV rows under tests/divergences/."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIV_DIR = ROOT / "tests" / "divergences"
OUT_MD = ROOT / "divergences.md"


def main() -> int:
    rows = []
    if DIV_DIR.exists():
        for path in sorted(DIV_DIR.glob("*.tsv")):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("date\t"):
                    continue
                parts = line.split("\t")
                if len(parts) < 8:
                    parts.extend([""] * (8 - len(parts)))
                rows.append(parts[:8])

    lines = [
        "# Divergence Ledger",
        "",
        "Generated from `tests/divergences/*.tsv` via `make divergences`. Do not edit by hand.",
        "",
        "| Date | Lane | Commit | Tape/Seed | Tick | Subsystem | Root Cause | Fix |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        escaped = [c.replace("|", "\\|") for c in r]
        lines.append("| " + " | ".join(escaped) + " |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
