from dataclasses import fields

import pytest

from kura.replay import ReplaySample, require_possible_hits, summarize_arm
from kura.workload import Query, StreamStats, describe


def sample(
    outcome: str | None,
    latency_ms: float = 1.0,
    *,
    status: int = 200,
    overhead_ms: float | None = 0.5,
    cache_errors: tuple[str, ...] = (),
) -> ReplaySample:
    return ReplaySample(
        "low", 16, "exact", "1", False, latency_ms, status, outcome, overhead_ms, cache_errors
    )


def stats(*prompts: str) -> StreamStats:
    return describe([Query(p, False, p) for p in prompts])


def test_exact_hits_and_coalesced_requests_count_as_served_by_the_cache() -> None:
    samples = [
        sample("miss", 50.0, overhead_ms=2.0),
        sample("exact_hit", 1.0),
        sample("coalesced", 30.0, overhead_ms=None),
        sample("miss", 60.0, overhead_ms=4.0),
    ]
    row = summarize_arm(samples, stats("a", "a", "a", "b"), wall_s=2.0)
    assert row["outcomes"] == {"coalesced": 1, "exact_hit": 1, "miss": 2}
    assert row["served_by_cache_share"] == 0.5
    assert row["exact_repeat_share"] == 0.5
    assert row["throughput_rps"] == 2.0
    assert row["latency_by_outcome_ms"]["miss"]["mean"] == 55.0
    assert row["overhead_by_outcome_ms"]["miss"]["mean"] == 3.0
    assert "coalesced" not in row["overhead_by_outcome_ms"]


def test_failures_lower_the_hit_rate_and_stay_out_of_latency() -> None:
    samples = [sample("exact_hit", 1.0), sample(None, 999.0, status=502)]
    row = summarize_arm(samples, stats("a", "a"), wall_s=1.0)
    assert row["errors"] == 1
    assert row["served_by_cache_share"] == 0.5
    assert row["latency_ms"]["n"] == 1


def test_the_direct_arm_has_no_outcomes() -> None:
    row = summarize_arm([sample(None, overhead_ms=None)], stats("a"), wall_s=1.0)
    assert row["outcomes"] == {}
    assert row["served_by_cache_share"] == 0
    assert row["overhead_by_outcome_ms"] == {}


def test_cache_errors_are_counted() -> None:
    samples = [sample("miss", cache_errors=("exact_get:TimeoutError",))] * 2
    row = summarize_arm(samples, stats("a", "b"), wall_s=1.0)
    assert row["cache_errors"] == {"exact_get:TimeoutError": 2}


def test_all_failed_and_empty() -> None:
    row = summarize_arm([sample(None, status=0)], stats("a"), wall_s=1.0)
    assert row["latency_ms"] is None
    with pytest.raises(ValueError, match="no samples"):
        summarize_arm([], stats("a"), wall_s=1.0)


def test_more_hits_than_repeats_is_refused() -> None:
    samples = [sample("exact_hit"), sample("coalesced")]
    require_possible_hits([sample("miss"), sample("exact_hit")], stats("a", "a"))
    with pytest.raises(ValueError, match="2 requests served by the cache, but only 1"):
        require_possible_hits(samples, stats("a", "a"))


def test_samples_have_no_field_for_question_text() -> None:
    assert "prompt" not in {f.name for f in fields(ReplaySample)}
