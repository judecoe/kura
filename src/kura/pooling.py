"""Pool repeated overhead runs into one result.

The overhead budget is judged on the p95 of all requests from several runs, not on
the average of each run's p95. Pooling only means something if the runs measured the
same thing, so runs that differ in machine, code or settings are refused.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kura.benchmarking import Sample, require_all_misses, summarize

# These name one run (its free port, its own namespace), so they always differ.
_PER_RUN_SETTINGS = frozenset({"KURA_LOCAL_BASE_URL", "KURA_MODELS"})
# Everything else in meta.json has to match, apart from what a run is called and what
# it found. So a field added later is compared unless someone decides otherwise.
_NOT_COMPARED = frozenset({"started_utc", "cache_failures_logged", "notes"})


class PoolError(ValueError):
    """The runs can't be pooled."""


@dataclass(frozen=True)
class Run:
    name: str
    meta: dict[str, Any]
    samples: list[Sample]


def load_run(path: Path) -> Run:
    """Read a results directory written by bench/overhead.py."""
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    with gzip.open(path / "raw.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    samples = [Sample(**{**r, "cache_errors": tuple(r.get("cache_errors", ()))}) for r in rows]
    return Run(path.resolve().name, meta, samples)


def pool(runs: Sequence[Run], concurrency: int) -> dict[str, Any]:
    """Each run's p95 overhead, and one summary of all their requests together.

    Raises PoolError for fewer than two runs, a repeated run, uncommitted code, runs
    that differ in anything that affects the result, a request that wasn't a miss, or a
    successful request with no overhead (it would drop out of the p95 unnoticed).
    """
    if len(runs) < 2:
        raise PoolError("need at least two runs")
    if len({run.name for run in runs}) < len(runs):
        raise PoolError("the same run is listed twice")
    first = runs[0]
    for run in runs:
        if run.meta["git"]["dirty"]:
            raise PoolError(f"{run.name} ran with uncommitted changes")
        if differing := _differences(first.meta, run.meta):
            raise PoolError(f"{first.name} and {run.name} differ in: {', '.join(differing)}")

    rows = {run.name: _summary(run.name, run.samples, concurrency) for run in runs}
    pooled = _summary("pooled", [s for run in runs for s in run.samples], concurrency)
    return {
        "concurrency": concurrency,
        "commit": first.meta["git"]["commit"],
        "machine": first.meta["machine"],
        "docker": first.meta.get("docker"),
        "p95_overhead_ms_by_run": {name: row["overhead_ms"]["p95"] for name, row in rows.items()},
        "pooled": {
            "requests": pooled["gateway"]["requests"],
            "errors": pooled["gateway"]["errors"],
            "overhead_ms": pooled["overhead_ms"],
            # A lookup cut off by its time limit is quick, so read these together.
            "cache_errors": pooled["cache_errors"],
        },
    }


def _summary(name: str, samples: Sequence[Sample], concurrency: int) -> dict[str, Any]:
    level = [s for s in samples if s.concurrency == concurrency]
    try:
        require_all_misses(level)
    except ValueError as exc:
        raise PoolError(f"{name} at {concurrency} concurrent: {exc}") from exc
    [row] = summarize(level, {})
    succeeded = row["gateway"]["requests"] - row["gateway"]["errors"]
    if row["overhead_samples"] != succeeded:
        raise PoolError(f"{name}: {succeeded - row['overhead_samples']} requests have no overhead")
    return row


def _differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Names of the metadata fields that differ, such as "git.commit"."""
    flat_a, flat_b = _flatten(a), _flatten(b)
    return sorted(k for k in flat_a.keys() | flat_b.keys() if flat_a.get(k) != flat_b.get(k))


def _flatten(meta: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in meta.items():
        if key in _NOT_COMPARED:
            continue
        if isinstance(value, dict):
            flat |= {f"{key}.{k}": v for k, v in value.items() if k not in _PER_RUN_SETTINGS}
        else:
            flat[key] = value
    return flat
