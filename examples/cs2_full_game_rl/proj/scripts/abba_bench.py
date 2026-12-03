#!/usr/bin/env python3
"""Fixed-corpus interleaved ABBA benchmark runner with digest verification.

Why ABBA instead of ABAB:
  Interleaving A, B, B, A across repeats cancels linear thermal and clock drift.
Why equal-digest gating:
  A speedup that silently changes simulation state or episode length is a bug,
  not an optimization.

Commands may print `digest=<hex>` (or any pattern matched by --digest-regex)
and an optional metric `sps=<float>` (matched by --metric-regex). If no metric
is printed, wall-clock seconds are compared (lower is better).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class Trial:
    index: int
    arm: str
    wall_sec: float
    metric: Optional[float]
    digest: Optional[str]


def run_trial(
    index: int,
    arm: str,
    cmd: str,
    digest_re: re.Pattern[str],
    metric_re: Optional[re.Pattern[str]],
    cwd: Optional[str],
) -> Trial:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(f"[trial {index} arm={arm}] command failed (rc={proc.returncode}): {cmd}\n")
        sys.stderr.write(proc.stdout)
        raise SystemExit(proc.returncode)

    d_match = digest_re.search(proc.stdout)
    digest = d_match.group(1) if d_match else None

    metric = None
    if metric_re is not None:
        m_match = metric_re.search(proc.stdout)
        if m_match:
            metric = float(m_match.group(1))
    return Trial(index=index, arm=arm, wall_sec=wall, metric=metric, digest=digest)


def summarize(values: List[float]) -> dict:
    med = statistics.median(values)
    lo = min(values)
    hi = max(values)
    spread_pct = ((hi - lo) / med * 100.0) if med != 0 else 0.0
    return {
        "n": len(values),
        "median": round(med, 6),
        "min": round(lo, 6),
        "max": round(hi, 6),
        "spread_pct": round(spread_pct, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an interleaved ABBA fixed-corpus benchmark.")
    parser.add_argument("--cmd-a", required=True, help="Baseline (A) shell command")
    parser.add_argument("--cmd-b", required=True, help="Candidate (B) shell command")
    parser.add_argument("--repeats", type=int, default=3, help="Number of ABBA blocks (default: 3 -> 6 runs/arm)")
    parser.add_argument("--warmup", type=int, default=0, help="Warmup runs per arm before measuring")
    parser.add_argument("--cwd", default=None, help="Working directory for commands")
    parser.add_argument("--digest-regex", default=r"digest=([0-9a-fA-F]+)", help="Regex with 1 capture group for digest")
    parser.add_argument("--metric-regex", default=None, help="Optional regex with 1 capture group for higher-is-better metric")
    parser.add_argument("--higher-is-better", action="store_true", help="Treat --metric-regex as higher-is-better (default if metric-regex set)")
    parser.add_argument("--lower-is-better", action="store_true", help="Treat --metric-regex as lower-is-better")
    parser.add_argument("--require-equal-digest", action="store_true", help="Fail if any digest is missing or differs across trials")
    parser.add_argument("--json-out", default=None, help="Write JSON receipt to path")
    args = parser.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    digest_re = re.compile(args.digest_regex)
    metric_re = re.compile(args.metric_regex) if args.metric_regex else None

    for w in range(args.warmup):
        run_trial(-1 - 2 * w, "A", args.cmd_a, digest_re, metric_re, args.cwd)
        run_trial(-2 - 2 * w, "B", args.cmd_b, digest_re, metric_re, args.cwd)

    schedule = ["A", "B", "B", "A"] * args.repeats
    trials: List[Trial] = []
    for idx, arm in enumerate(schedule, start=1):
        cmd = args.cmd_a if arm == "A" else args.cmd_b
        trials.append(run_trial(idx, arm, cmd, digest_re, metric_re, args.cwd))

    digests = {t.digest for t in trials}
    digest_ok = True
    if args.require_equal_digest:
        if None in digests or len(digests) != 1:
            digest_ok = False

    use_metric = metric_re is not None and all(t.metric is not None for t in trials)
    if metric_re is not None and not use_metric:
        raise SystemExit("--metric-regex was provided but did not match every trial output")

    higher_better = True if (use_metric and not args.lower_is_better) else False
    if args.higher_is_better:
        higher_better = True

    def extract_values(arm: str) -> List[float]:
        out: List[float] = []
        for t in trials:
            if t.arm != arm:
                continue
            if use_metric:
                if t.metric is None:
                    raise SystemExit(f"missing metric on trial {t.index}")
                out.append(t.metric)
            else:
                out.append(t.wall_sec)
        return out

    sum_a = summarize(extract_values("A"))
    sum_b = summarize(extract_values("B"))

    if higher_better:
        delta_pct = (sum_b["median"] - sum_a["median"]) / sum_a["median"] * 100.0
        unit = "metric (higher better)"
    else:
        delta_pct = (sum_a["median"] - sum_b["median"]) / sum_a["median"] * 100.0
        unit = "wall_sec (lower better)"

    noise_floor = max(sum_a["spread_pct"], sum_b["spread_pct"])
    above_noise = abs(delta_pct) > noise_floor

    report = {
        "order": "ABBA",
        "repeats": args.repeats,
        "unit": unit,
        "arm_a": sum_a,
        "arm_b": sum_b,
        "speedup_pct": round(delta_pct, 3),
        "noise_floor_pct": round(noise_floor, 3),
        "above_noise": above_noise,
        "digests": sorted(d for d in digests if d is not None),
        "digest_equal": len(digests) == 1 and None not in digests,
        "trials": [asdict(t) for t in trials],
    }

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"ABBA benchmark ({args.repeats} blocks, {unit})")
    print(f"  Arm A: median={sum_a['median']:.6f}  min={sum_a['min']:.6f}  max={sum_a['max']:.6f}  spread={sum_a['spread_pct']:.2f}%")
    print(f"  Arm B: median={sum_b['median']:.6f}  min={sum_b['min']:.6f}  max={sum_b['max']:.6f}  spread={sum_b['spread_pct']:.2f}%")
    print(f"  Delta: {delta_pct:+.2f}%  noise_floor={noise_floor:.2f}%  above_noise={above_noise}")
    print(f"  Digests: {report['digests']}  equal={report['digest_equal']}")

    if not digest_ok:
        sys.stderr.write("ERROR: --require-equal-digest failed (missing or mismatched digests across trials)\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
