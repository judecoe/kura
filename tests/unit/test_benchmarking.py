import pytest

from kura.benchmarking import Sample, latency_summary, summarize


def _direct(c: int, ms: float, status: int = 200) -> Sample:
    return Sample("direct", c, ms, status)


def _gateway(
    c: int, ms: float, overhead: float | None, status: int = 200, outcome: str = "miss"
) -> Sample:
    return Sample("gateway", c, ms, status, "r", overhead, outcome)


def test_overhead_is_percentile_of_per_request_overhead() -> None:
    samples = [_direct(1, 50.0 + i) for i in range(20)]
    samples += [_gateway(1, 52.0 + i, overhead=float(i)) for i in range(20)]
    [row] = summarize(samples, {("direct", 1): 2.0, ("gateway", 1): 2.0})
    assert row["overhead_ms"] == {"p50": 9.0, "p95": 18.0, "p99": 19.0}
    assert row["overhead_samples"] == 20
    assert row["direct"]["latency_ms"]["p95"] == 68.0
    assert row["gateway"]["latency_ms"]["p95"] == 70.0
    assert row["client_percentile_difference_ms"]["p95"] == 2.0
    assert row["direct"]["throughput_rps"] == 10.0
    assert row["gateway_outcomes"] == {"miss": 20}


def test_failures_are_counted_not_averaged_in() -> None:
    samples = [_direct(4, 10.0), _direct(4, 1.0, status=502)]
    samples += [_gateway(4, 12.0, 1.0), _gateway(4, 0.5, 0.1, status=502)]
    [row] = summarize(samples, {})
    assert row["direct"]["errors"] == 1
    assert row["direct"]["latency_ms"]["p50"] == 10.0
    assert row["gateway"]["errors"] == 1
    assert row["overhead_ms"]["p50"] == 1.0
    assert row["direct"]["throughput_rps"] is None


def test_rows_are_sorted_by_concurrency_and_handle_missing_arms() -> None:
    rows = summarize([_gateway(16, 1.0, 0.5), _direct(1, 1.0)], {})
    assert [r["concurrency"] for r in rows] == [1, 16]
    assert rows[0]["gateway"]["latency_ms"] is None
    assert rows[0]["overhead_ms"] is None
    assert rows[0]["client_percentile_difference_ms"] is None
    assert rows[1]["direct"]["latency_ms"] is None


def test_latency_summary() -> None:
    summary = latency_summary([float(v) for v in range(1, 101)])
    assert summary == {"p50": 50.0, "p95": 95.0, "p99": 99.0, "mean": 50.5, "n": 100}


def test_latency_summary_rejects_empty() -> None:
    with pytest.raises(ValueError, match="no latencies"):
        latency_summary([])
