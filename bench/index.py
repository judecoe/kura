"""Cost of keeping the semantic index at its fixed capacity.

Two parts:

  removal:  one FAISS removal call, by index size and number of entries removed.
            FAISS shifts the vectors it keeps, so the cost depends on index size
            far more than on how many entries go.
  at capacity: inserts and lookups on a full SemanticCache, evicting 1% at a time
            (what Kura does) and one at a time (the alternative we rejected).

Vectors are random unit vectors, so no two are near-duplicates and every insert is
stored. Embedding is not included; bench/embedding.py measures it.

Usage:  uv run python bench/index.py
Output: bench/results/index-<UTC timestamp>/{meta,summary}.json, raw.jsonl.gz
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from kura.benchmarking import latency_summary, machine_info
from kura.boundary import Cacheable, classify
from kura.cache.base import CacheEntry
from kura.cache.semantic import SemanticCache
from kura.embedding import Vector
from kura.keys import CacheKey
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse

SEED = 20261212
DIM = 384
SIZES = (1_000, 10_000, 50_000)
BATCHES = (1, 10, 100)
REMOVALS = 100  # timed removal calls per size and batch
CAPACITY = 10_000  # the default KURA_SEMANTIC_CAPACITY
OPERATIONS = 1_000  # timed inserts, then lookups, at capacity


def unit_vectors(rng: np.random.Generator, n: int) -> Vector:
    vectors = rng.normal(size=(n, DIM)).astype(np.float32)
    out: Vector = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return out


def time_removals(rng: np.random.Generator, size: int, batch: int) -> list[float]:
    """Remove `batch` random entries and refill, REMOVALS times. Times only the removal."""
    vectors = unit_vectors(rng, size)
    index = faiss.IndexIDMap(faiss.IndexFlatIP(DIM))
    index.add_with_ids(vectors, np.arange(size, dtype=np.int64))
    live, next_id = np.arange(size, dtype=np.int64), size
    times: list[float] = []
    for _ in range(REMOVALS):
        picked = rng.choice(size, batch, replace=False)
        selector = faiss.IDSelectorBatch(live[picked])
        start = time.perf_counter()
        removed = index.remove_ids(selector)
        times.append((time.perf_counter() - start) * 1000)
        if removed != batch:
            raise RuntimeError(f"removed {removed} entries, expected {batch}")
        new = np.arange(next_id, next_id + batch, dtype=np.int64)
        index.add_with_ids(vectors[:batch], new)
        live[picked], next_id = new, next_id + batch
    return times


class PrecomputedEmbedder:
    """Prompt "17" embeds to row 17, instantly."""

    dim = DIM

    def __init__(self, vectors: Vector) -> None:
        self._vectors = vectors

    async def embed(self, text: str) -> Vector | None:
        row: Vector = self._vectors[int(text)]
        return row

    async def aclose(self) -> None:
        return None


def cache_key(i: int) -> CacheKey:
    request = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": str(i)}], "temperature": 0}
    )
    decision = classify(request, "bench:m@1")
    if not isinstance(decision, Cacheable):
        raise RuntimeError(f"benchmark request isn't cacheable: {decision}")
    return decision.key


async def timed(op: Callable[[int], Awaitable[object]], ids: range) -> list[float]:
    times: list[float] = []
    for i in ids:
        start = time.perf_counter()
        await op(i)
        times.append((time.perf_counter() - start) * 1000)
    return times


async def time_full_cache(rng: np.random.Generator, evict_batch: int) -> dict[str, list[float]]:
    vectors = unit_vectors(rng, CAPACITY + OPERATIONS)
    cache = SemanticCache(PrecomputedEmbedder(vectors), threshold=0.9, capacity=CAPACITY)
    cache._evict_batch = evict_batch
    now = time.time()
    choice = {"index": 0, "message": {"role": "assistant", "content": "a"}}
    response = ChatCompletionResponse.model_validate(
        {"id": "r", "created": 0, "model": "m", "choices": [choice | {"finish_reason": "stop"}]}
    )
    entry = CacheEntry(response, "bench", now, now + 3600)
    keys = [cache_key(i) for i in range(CAPACITY + OPERATIONS)]
    for i in range(CAPACITY):
        await cache.put(keys[i], entry)
    if len(cache) != CAPACITY:
        raise RuntimeError(f"cache holds {len(cache)} entries, expected {CAPACITY}")
    new = range(CAPACITY, CAPACITY + OPERATIONS)
    inserts = await timed(lambda i: cache.put(keys[i], entry), new)
    lookups = await timed(lambda i: cache.get(keys[i]), new)
    if not CAPACITY - evict_batch < len(cache) <= CAPACITY:
        raise RuntimeError(f"cache holds {len(cache)} entries after eviction")
    await cache.aclose()
    return {"insert": inserts, "lookup": lookups}


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    status = git("status", "--porcelain", "--", ".", ":(exclude)bench/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status)}


def run(args: argparse.Namespace) -> Path:
    git = git_state()  # before writing anything
    rng = np.random.default_rng(SEED)
    summary: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []

    def record(run_id: dict[str, Any], times: list[float]) -> None:
        stats = latency_summary(times) | {"max": round(max(times), 3)}
        summary.append({**run_id, "latency_ms": stats})
        raw.extend({**run_id, "latency_ms": round(t, 4)} for t in times)
        name = " ".join(f"{k}={v}" for k, v in run_id.items())
        print(f"{name}: {stats}", file=sys.stderr)

    for size in SIZES:
        for batch in BATCHES:
            record(
                {"part": "removal", "index_size": size, "removed": batch},
                time_removals(rng, size, batch),
            )
    for evict_batch in (CAPACITY // 100, 1):
        for op, times in asyncio.run(time_full_cache(rng, evict_batch)).items():
            record({"part": "at_capacity", "evict_batch": evict_batch, "op": op}, times)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"index-{stamp}"
    out.mkdir(parents=True)
    with gzip.open(out / "raw.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in raw)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    meta = {
        "benchmark": "index",
        "finished_utc": stamp,
        "seed": SEED,
        "dim": DIM,
        "capacity": CAPACITY,
        "vectors": "random unit vectors; one caller at a time; embedding excluded",
        "git": git,
        "machine": machine_info(),
        "packages": {p: version(p) for p in ("faiss-cpu", "numpy")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index cost at fixed capacity")
    parser.add_argument("--out-dir", default="bench/results")
    print(run(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
