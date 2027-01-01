import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from kura.benchmarking import Sample
from kura.pooling import PoolError, Run, load_run, pool


def _sample(overhead: float | None, **changes: Any) -> Sample:
    return replace(Sample("gateway", 16, 60.0, 200, "r", overhead, "miss"), **changes)


def _run(name: str, overheads: list[float], **meta: Any) -> Run:
    base: dict[str, Any] = {
        "started_utc": name,
        "levels": [16],
        "git": {"commit": "abc", "dirty": False},
        "machine": {"cpu": "test"},
        "gateway": {"KURA_MODELS": name, "KURA_EMBED_THREADS": "3"},
    }
    return Run(name, base | meta, [_sample(v) for v in overheads])


def test_pooled_p95_comes_from_all_requests_not_from_each_runs_p95() -> None:
    fast, slow = _run("a", [1.0] * 99), _run("b", [100.0])
    result = pool([fast, slow], 16)
    assert result["p95_overhead_ms_by_run"] == {"a": 1.0, "b": 100.0}
    assert result["pooled"]["overhead_ms"]["p95"] == 1.0
    assert result["pooled"]["requests"] == 100


def test_timeouts_and_failures_are_added_up() -> None:
    a, b = _run("a", [1.0]), _run("b", [1.0])
    a.samples.append(_sample(2.0, cache_errors=("semantic_get:TimeoutError",)))
    b.samples.append(_sample(2.0, cache_errors=("semantic_get:TimeoutError",)))
    b.samples.append(_sample(None, status=502, outcome=None))
    pooled = pool([a, b], 16)["pooled"]
    assert pooled["cache_errors"] == {"semantic_get:TimeoutError": 2}
    assert (pooled["requests"], pooled["errors"]) == (5, 1)


def test_other_concurrency_levels_are_left_out() -> None:
    a, b = _run("a", [1.0]), _run("b", [1.0])
    a.samples.append(_sample(500.0, concurrency=64))
    assert pool([a, b], 16)["pooled"]["requests"] == 2


@pytest.mark.parametrize(
    ("meta", "field"),
    [
        ({"git": {"commit": "def", "dirty": False}}, "git.commit"),
        ({"machine": {"cpu": "other"}}, "machine.cpu"),
        ({"gateway": {"KURA_EMBED_THREADS": "1"}}, "gateway.KURA_EMBED_THREADS"),
        ({"levels": [1, 16]}, "levels"),
        ({"docker": {"NCPU": 8}}, "docker.NCPU"),
        ({"a_field_added_later": 1}, "a_field_added_later"),
    ],
)
def test_runs_that_measured_different_things_are_refused(meta: dict[str, Any], field: str) -> None:
    with pytest.raises(PoolError, match=field):
        pool([_run("a", [1.0]), _run("b", [1.0], **meta)], 16)


def test_uncommitted_code_is_refused() -> None:
    dirty = {"git": {"commit": "abc", "dirty": True}}
    with pytest.raises(PoolError, match="uncommitted"):
        pool([_run("a", [1.0], **dirty), _run("b", [1.0], **dirty)], 16)


def test_one_run_or_the_same_run_twice_is_refused() -> None:
    run = _run("a", [1.0])
    with pytest.raises(PoolError, match="at least two"):
        pool([run], 16)
    with pytest.raises(PoolError, match="twice"):
        pool([run, run], 16)


@pytest.mark.parametrize(
    ("bad", "message"),
    [(_sample(1.0, outcome="exact_hit"), "only cache misses"), (_sample(None), "no overhead")],
)
def test_requests_that_would_flatter_the_result_are_refused(bad: Sample, message: str) -> None:
    a, b = _run("a", [1.0]), _run("b", [1.0])
    b.samples.append(bad)
    with pytest.raises(PoolError, match=message):
        pool([a, b], 16)


def test_a_level_nobody_ran_is_refused() -> None:
    with pytest.raises(PoolError, match="64 concurrent"):
        pool([_run("a", [1.0]), _run("b", [1.0])], 64)


def test_load_run_reads_what_the_benchmark_writes(tmp_path: Path) -> None:
    run = _run("a", [1.0])
    sample = _sample(1.0, cache_errors=("exact_get:TimeoutError",))
    (tmp_path / "meta.json").write_text(json.dumps(run.meta))
    with gzip.open(tmp_path / "raw.jsonl.gz", "wt") as f:
        f.write(json.dumps(asdict(sample)) + "\n")
    assert load_run(tmp_path) == Run(tmp_path.name, run.meta, [sample])
