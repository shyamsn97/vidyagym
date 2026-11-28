"""Percentile helpers with seconds-in, unchanged-unit output semantics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def percentile(values: Sequence[float], rank: float) -> float:
    if not values:
        raise ValueError("percentile needs at least one value")
    return float(np.percentile(values, rank))


def percentile_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50": percentile(values, 50),
        "p99": percentile(values, 99),
        "n": float(len(values)),
    }


__all__ = ["percentile", "percentile_summary"]
