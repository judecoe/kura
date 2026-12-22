"""Summaries for latency benchmarks.

Overhead definition (fixed before measuring): per request, overhead is the
gateway's total handling time minus the time spent inside the backend call,
as logged by the gateway itself. We report percentiles of that per-request
value. The difference between client-side percentiles through the gateway and
direct to the backend is reported only as a cross-check: a difference of p95s
is not the p95 of the differences.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from kura.stats import percentile

Arm = Literal["direct", "gateway"]
PERCENTILES = (50, 95, 99)


@dataclass(frozen=True)
class Sample:
    """One measured request."""

    arm: Arm
    concurrency: int
    latency_ms: float  # client-observed
    status: int
    request_id: str | None = None  # gateway arm only
    internal_overhead_ms: float | None = None  # gateway arm only, from the gateway log
    outcome: str | None = None  # gateway arm only, x-kura-cache header
    cache_errors: tuple[str, ...] = ()  # gateway arm only, from the gateway log


def latency_summary(values_ms: Sequence[float]) -> dict[str, float]:
    """p50/p95/p99, mean and count for a list of latencies. Raises on empty input."""
    if not values_ms:
        raise ValueError("no latencies to summarize")
    pcts = {f"p{p}": round(percentile(values_ms, p), 3) for p in PERCENTILES}
    return {**pcts, "mean": round(sum(values_ms) / len(values_ms), 3), "n": len(values_ms)}


def cpu_model() -> str:
    """The CPU's marketing name, or "unknown". `platform.machine()` only says
    "AMD64" or "arm64", which doesn't identify the machine a result came from."""
    try:
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as reg:
                name = str(winreg.QueryValueEx(reg, "ProcessorNameString")[0])
        elif sys.platform == "darwin":
            cmd = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
            name = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout  # noqa: S603
        else:
            lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            name = next(ln.split(":", 1)[1] for ln in lines if ln.startswith("model name"))
    except (OSError, subprocess.SubprocessError, StopIteration):
        return "unknown"
    return name.strip() or "unknown"


def machine_info() -> dict[str, Any]:
    """Machine fields for every benchmark's meta.json. Latency results are only
    comparable between runs where these match. No hostname: results are public."""
    return {
        "cpu": cpu_model(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def git_state() -> dict[str, Any]:
    """The commit a result came from, and whether the tree had uncommitted changes.
    bench/results is excluded, so a run's own output doesn't count."""

    def git(*args: str) -> str:
        cmd = ["git", *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()  # noqa: S603

    status = git("status", "--porcelain", "--", ".", ":(exclude)bench/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status)}


def _percentiles(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {f"p{p}": round(percentile(values, p), 3) for p in PERCENTILES}


def summarize(
    samples: Iterable[Sample], wall_s: dict[tuple[Arm, int], float]
) -> list[dict[str, Any]]:
    """One summary row per concurrency level.

    Only successful (2xx) requests enter the latency figures; failures are
    counted separately so they can't make latency look better by dropping out
    unnoticed. wall_s holds each (arm, concurrency) run's wall-clock duration,
    for throughput.
    """
    by_level: dict[int, list[Sample]] = {}
    for s in samples:
        by_level.setdefault(s.concurrency, []).append(s)

    rows: list[dict[str, Any]] = []
    for level in sorted(by_level):
        row: dict[str, Any] = {"concurrency": level}
        for arm in ("direct", "gateway"):
            arm_samples = [s for s in by_level[level] if s.arm == arm]
            ok = [s for s in arm_samples if 200 <= s.status < 300]
            wall = wall_s.get((arm, level))
            row[arm] = {
                "requests": len(arm_samples),
                "errors": len(arm_samples) - len(ok),
                "latency_ms": _percentiles([s.latency_ms for s in ok]),
                "throughput_rps": round(len(arm_samples) / wall, 1) if wall else None,
            }
        gateway_ok = [s for s in by_level[level] if s.arm == "gateway" and 200 <= s.status < 300]
        internal = [
            s.internal_overhead_ms for s in gateway_ok if s.internal_overhead_ms is not None
        ]
        row["overhead_ms"] = _percentiles(internal)
        row["overhead_samples"] = len(internal)
        row["gateway_outcomes"] = _count(s.outcome for s in gateway_ok)
        # Always read next to overhead: a lookup cut off by its time limit is
        # quick, so failures can make overhead look better than it is.
        row["cache_errors"] = _count(e for s in gateway_ok for e in s.cache_errors)
        direct, gateway = row["direct"]["latency_ms"], row["gateway"]["latency_ms"]
        row["client_percentile_difference_ms"] = (
            {k: round(gateway[k] - direct[k], 3) for k in gateway} if direct and gateway else None
        )
        rows.append(row)
    return rows


def require_all_misses(samples: Iterable[Sample]) -> None:
    """Raise ValueError if any successful gateway request wasn't a cache miss.

    Prompts are seeded, so they repeat from run to run, and a cache that outlives
    a run (Redis) can answer them. Hits are fast, so they'd pass as low overhead.
    """
    outcomes = _count(s.outcome for s in samples if s.arm == "gateway" and s.status == 200)
    if set(outcomes) != {"miss"}:
        raise ValueError(f"expected only cache misses, got {outcomes}")


def _count(values: Iterable[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in values:
        key = v if v is not None else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts
