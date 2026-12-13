"""Small, dependency-free statistics helpers shared by analysis and benchmarks."""

from __future__ import annotations

import math
from collections.abc import Sequence


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of values <= it.

    Nearest-rank always returns an observed value (no interpolation), which is
    the convention for latency SLOs: "p95 = 30 ms" means a real request took 30 ms.
    Raises ValueError on empty input or p outside [0, 100].
    """
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 <= p <= 100:
        raise ValueError(f"p must be in [0, 100], got {p}")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]
