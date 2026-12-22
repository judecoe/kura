"""Sweep thresholds, pick the loosest one that meets the correctness target, and
check it on held-out data.

A pair hits at threshold t if its score is at least t, the same comparison the
semantic cache makes. Among hits, a false hit is a pair whose answers aren't
interchangeable. The false-hit rate is false hits / hits, and the target applies
to the upper end of its two-sided Clopper-Pearson interval.

The tuning set must beat the target by TUNING_HEADROOM. Choosing the loosest
threshold that only just passes favors thresholds where the tuning half happened
to be lucky, and the held-out half then often misses the target. In simulations
at QQP's size, choosing at the target verified 62% of the time and choosing one
point under it verified 100% (docs/decisions.md). The held-out check itself
always uses the target.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kura.stats import clopper_pearson
from kura.tune.scores import Scores

# Every threshold the sweep tries: 0.500 to 1.000 in steps of 0.001.
GRID = tuple(round(0.5 + i / 1000, 3) for i in range(501))
TUNING_HEADROOM = 0.01  # the tuning set's upper bound must be at most target - this


@dataclass(frozen=True)
class Point:
    """What a threshold does to one set of pairs."""

    threshold: float
    pairs: int  # all pairs, unreadable ones included (they always miss)
    acceptable: int  # pairs labeled acceptable
    hits: int
    false_hits: int
    interval: tuple[float, float] | None  # of the false-hit rate; None without hits

    @property
    def false_hit_rate(self) -> float | None:
        return self.false_hits / self.hits if self.hits else None

    @property
    def hit_share(self) -> float:
        """Share of all pairs that hit. Depends on the dataset's mix of pairs."""
        return self.hits / self.pairs

    @property
    def recall(self) -> float | None:
        """Share of acceptable pairs that hit."""
        return (self.hits - self.false_hits) / self.acceptable if self.acceptable else None

    def meets(self, target: float) -> bool:
        return self.interval is not None and self.interval[1] <= target


def sweep(
    scores: Scores,
    acceptable: Sequence[bool],
    thresholds: Sequence[float] = GRID,
    confidence: float = 0.95,
) -> list[Point]:
    """One Point per threshold. NaN scores never hit."""
    labels = np.asarray(acceptable, dtype=bool)
    if labels.shape != scores.shape:
        raise ValueError("scores and labels differ in length")
    readable = ~np.isnan(scores)
    every = np.sort(scores[readable])
    wrong = np.sort(scores[readable & ~labels])
    points = []
    for t in thresholds:
        # Scores at or above t: everything from the first one that isn't below it.
        hits = len(every) - int(np.searchsorted(every, t, side="left"))
        false_hits = len(wrong) - int(np.searchsorted(wrong, t, side="left"))
        interval = clopper_pearson(false_hits, hits, confidence) if hits else None
        points.append(Point(t, len(scores), int(labels.sum()), hits, false_hits, interval))
    return points


def near_miss_floor(scores: Sequence[float], thresholds: Sequence[float] = GRID) -> float | None:
    """The lowest threshold at which no near-miss pair hits: the first one above
    every score. None if even the strictest threshold lets one through. Pairs
    that can't be embedded never hit, so they are left out by the caller."""
    highest = max(scores, default=-1.0)
    return next((t for t in thresholds if t > highest), None)


def choose(points: Sequence[Point], target: float, floor: float | None = None) -> Point | None:
    """The loosest threshold at or above `floor` that meets the target, or None."""
    allowed = [p for p in points if floor is None or p.threshold >= floor]
    return next((p for p in sorted(allowed, key=lambda p: p.threshold) if p.meets(target)), None)


@dataclass(frozen=True)
class Recommendation:
    target: float
    labels_only: Point | None  # tuning set, ignoring the near-miss pairs
    floor: float | None  # from the near-miss pairs; None if there were none to check
    chosen: Point | None  # tuning set, near-miss pairs respected
    held_out: Point | None  # the chosen threshold on the held-out set

    @property
    def verified(self) -> bool:
        """The only result that may become gateway config."""
        return self.held_out is not None and self.held_out.meets(self.target)


def recommend(
    tuning: Sequence[Point],
    held_out: Sequence[Point],
    target: float,
    near_miss_scores: Sequence[float] | None,
) -> Recommendation:
    """Choose on the tuning set with TUNING_HEADROOM, then measure the choice once
    on the held-out set against the target itself. The held-out result is never
    used to choose again."""
    if target <= TUNING_HEADROOM:
        raise ValueError(f"target must be above the tuning headroom ({TUNING_HEADROOM})")
    tuning_target = target - TUNING_HEADROOM
    floor = None if near_miss_scores is None else near_miss_floor(near_miss_scores)
    if near_miss_scores is not None and floor is None:
        return Recommendation(target, choose(tuning, tuning_target), None, None, None)
    chosen = choose(tuning, tuning_target, floor)
    checked = None
    if chosen is not None:
        checked = next(p for p in held_out if p.threshold == chosen.threshold)
    return Recommendation(target, choose(tuning, tuning_target), floor, chosen, checked)
