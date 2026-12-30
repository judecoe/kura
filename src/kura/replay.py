"""Summaries for the workload replay benchmark (bench/replay.py).

The replay sends one query stream (kura.workload) three ways: straight to the
backend, through the gateway with caching off, and through the gateway with the
exact cache. All arms get the same requests in the same order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from kura.benchmarking import latency_summary
from kura.workload import StreamStats

type ReplayArm = Literal["direct", "no_cache", "exact"]

# Answered without a backend call for this request.
SERVED_BY_CACHE = frozenset({"exact_hit", "coalesced"})


@dataclass(frozen=True)
class ReplaySample:
    """One replayed request. It names its QQP pair but never holds the question
    text, because raw results are committed."""

    level: str
    concurrency: int
    arm: ReplayArm
    pair_id: str
    paraphrased: bool
    latency_ms: float  # client-observed
    status: int
    outcome: str | None = None  # gateway arms only, like the fields below
    overhead_ms: float | None = None  # None for coalesced requests too
    cache_errors: tuple[str, ...] = ()


def summarize_arm(
    samples: Sequence[ReplaySample], stats: StreamStats, wall_s: float
) -> dict[str, Any]:
    """Results of one arm on one stream.

    Hit rates are shares of all requests, failed ones included, so failures can't
    raise them. Latency covers successful requests only, overall and by outcome.
    `exact_repeat_share` is the most an exact cache could have served.
    """
    if not samples:
        raise ValueError("no samples to summarize")
    ok = [s for s in samples if 200 <= s.status < 300]
    outcomes = sorted({s.outcome for s in ok if s.outcome is not None})
    by_outcome = {o: [s for s in ok if s.outcome == o] for o in outcomes}
    overhead = {
        o: latency_summary(values)
        for o, group in by_outcome.items()
        if (values := [s.overhead_ms for s in group if s.overhead_ms is not None])
    }
    served = sum(s.outcome in SERVED_BY_CACHE for s in ok)
    errors: dict[str, int] = {}
    for s in samples:
        for error in s.cache_errors:
            errors[error] = errors.get(error, 0) + 1
    return {
        "requests": len(samples),
        "errors": len(samples) - len(ok),
        "outcomes": {o: len(group) for o, group in by_outcome.items()},
        "served_by_cache_share": served / len(samples),
        "exact_repeat_share": stats.exact_repeat_share,
        "throughput_rps": round(len(samples) / wall_s, 1),
        "latency_ms": latency_summary([s.latency_ms for s in ok]) if ok else None,
        "latency_by_outcome_ms": {
            o: latency_summary([s.latency_ms for s in group]) for o, group in by_outcome.items()
        },
        "overhead_by_outcome_ms": overhead,
        "cache_errors": errors,
    }


def require_possible_hits(samples: Sequence[ReplaySample], stats: StreamStats) -> None:
    """Raise ValueError if the cache served more requests than the stream repeats.

    That can only happen if it held answers from before the run, which would
    inflate the hit rate.
    """
    served = sum(s.outcome in SERVED_BY_CACHE for s in samples)
    repeats = stats.requests - stats.distinct_prompts
    if served > repeats:
        raise ValueError(f"{served} requests served by the cache, but only {repeats} are repeats")
