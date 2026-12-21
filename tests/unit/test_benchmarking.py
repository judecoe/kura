import sys
from pathlib import Path

import pytest

from kura.benchmarking import (
    Sample,
    cpu_model,
    latency_summary,
    machine_info,
    require_all_misses,
    summarize,
)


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


def test_machine_info_identifies_the_cpu() -> None:
    info = machine_info()
    assert set(info) == {"cpu", "platform", "machine", "cpu_count", "python"}
    assert info["cpu"] == cpu_model()
    assert info["cpu"]


def test_cpu_model_is_unknown_when_it_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    def unreadable(*_: object, **__: object) -> str:
        raise OSError

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert cpu_model() == "unknown"


def test_cache_errors_are_reported_next_to_overhead() -> None:
    timed_out = Sample("gateway", 1, 52.0, 200, "r", 1.0, "miss", ("exact_get:TimeoutError",))
    [row] = summarize([_gateway(1, 52.0, overhead=1.0), timed_out], {})
    assert row["cache_errors"] == {"exact_get:TimeoutError": 1}


def test_a_miss_benchmark_rejects_hits() -> None:
    miss, hit = _gateway(1, 52.0, 1.0), _gateway(1, 2.0, 1.0, outcome="exact_hit")
    require_all_misses([_direct(1, 50.0), miss])
    with pytest.raises(ValueError, match="exact_hit"):
        require_all_misses([miss, hit])
    with pytest.raises(ValueError, match="only cache misses"):
        require_all_misses([_direct(1, 50.0)])  # no gateway samples at all
