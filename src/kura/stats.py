"""Small, dependency-free statistics helpers shared by analysis and benchmarks."""

from __future__ import annotations

import functools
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


def regularized_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b), the CDF of a Beta(a, b) distribution at x.

    Evaluated with the standard continued fraction (Numerical Recipes, section
    6.4), using the symmetry I_x(a, b) = 1 - I_{1-x}(b, a) where that converges
    faster. Raises ValueError if a or b isn't positive, or if the fraction fails
    to converge.
    """
    if a <= 0 or b <= 0:
        raise ValueError(f"a and b must be positive, got {a}, {b}")
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _beta_fraction(x, a, b) / a
    return 1 - math.exp(log_front) * _beta_fraction(1 - x, b, a) / b


def _beta_fraction(x: float, a: float, b: float) -> float:
    """The continued fraction for I_x(a, b), by the modified Lentz method."""
    tiny, eps = 1e-300, 1e-15
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    result = d
    # Converges in about sqrt(max(a, b)) steps, so even a million trials is quick.
    for m in range(1, 100_000):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + numerator * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= c * d
        if abs(c * d - 1) < eps:
            return result
    raise ValueError(f"incomplete beta did not converge (x={x}, a={a}, b={b})")


def _beta_quantile(q: float, a: float, b: float) -> float:
    """The x with I_x(a, b) = q, by bisection (I_x rises with x)."""
    low, high = 0.0, 1.0
    for _ in range(60):  # 2^-60 is far below float precision near the answer
        middle = (low + high) / 2
        if regularized_beta(middle, a, b) < q:
            low = middle
        else:
            high = middle
    return (low + high) / 2


# Cached: a threshold sweep asks for the same counts many times over.
@functools.lru_cache(maxsize=65_536)
def clopper_pearson(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Clopper-Pearson ("exact") interval for a binomial proportion.

    It inverts the binomial test, so its coverage is never below `confidence`
    for any true proportion. Intervals such as Wilson's are narrower but can
    fall below it. Raises ValueError on impossible counts.
    """
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError(f"need 0 <= successes <= trials and trials >= 1, got {successes}/{trials}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    tail = (1 - confidence) / 2
    lower = 0.0 if successes == 0 else _beta_quantile(tail, successes, trials - successes + 1)
    upper = (
        1.0 if successes == trials else _beta_quantile(1 - tail, successes + 1, trials - successes)
    )
    return lower, upper
