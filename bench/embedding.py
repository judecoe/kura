"""Embedding latency through the gateway's own embedder.

Each prompt is embedded alone (request batching is out of scope), from N
callers at once. Latency includes queueing for a worker thread, because a
request waits for that too. Two kinds of load:

  embed only:    callers do nothing else, so the embedder is saturated
  backend wait:  callers also wait 50 ms between embeddings, like requests that
                 miss and go to the backend. This is the overhead budget's case.

The week 1 run used an older version of this script that compared torch with
ONNX. tests/unit/test_embedding.py now checks our vectors against torch's.

Usage:  uv run python bench/embedding.py [--queries 400]
Output: bench/results/embedding-<UTC timestamp>/{meta,summary}.json, raw.jsonl.gz
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from kura.benchmarking import latency_summary, machine_info
from kura.datasets.qqp import read_labeled_pairs, sample_questions, verify_checksum
from kura.embedding import MODELS, OnnxEmbedder

SEED = 20261212
POOLS = ((4, 0), (8, 1))  # (workers, threads per embedding; 0 is onnxruntime's default)
LOADS = ((1, 0.0), (4, 0.0), (16, 0.0), (16, 0.050))  # (callers, backend wait in seconds)
WARMUP_CALLS = 50


async def measure(
    embedder: OnnxEmbedder, texts: list[str], callers: int, wait_s: float
) -> tuple[list[float], float]:
    """Per-call latency in ms, and the wall-clock seconds for the whole run."""
    remaining = iter(texts)
    latencies: list[float] = []

    async def caller() -> None:
        for text in remaining:  # shared, so callers take the next text when free
            start = time.perf_counter()
            await embedder.embed(text)
            latencies.append((time.perf_counter() - start) * 1000)
            if wait_s:
                await asyncio.sleep(wait_s)

    start = time.perf_counter()
    await asyncio.gather(*(caller() for _ in range(callers)))
    return latencies, time.perf_counter() - start


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    status = git("status", "--porcelain", "--", ".", ":(exclude)bench/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status)}


async def run(args: argparse.Namespace) -> Path:
    git = git_state()  # before writing anything
    verify_checksum(args.qqp_zip)
    pairs = read_labeled_pairs(args.qqp_zip)
    texts = sample_questions(pairs, WARMUP_CALLS + args.queries * len(LOADS), seed=SEED)
    warmup, measured = texts[:WARMUP_CALLS], texts[WARMUP_CALLS:]

    summary: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    for model in MODELS:
        for workers, threads in POOLS:
            embedder = OnnxEmbedder(model, workers=workers, threads_per_call=threads)
            await measure(embedder, warmup, 4, 0.0)
            for i, (callers, wait_s) in enumerate(LOADS):
                chunk = measured[i * args.queries : (i + 1) * args.queries]
                latencies, wall = await measure(embedder, chunk, callers, wait_s)
                run_id = {
                    "model": model,
                    "workers": workers,
                    "threads_per_call": threads,
                    "callers": callers,
                    "backend_wait_ms": wait_s * 1000,
                }
                stats = latency_summary(latencies)
                summary.append(
                    {**run_id, "latency_ms": stats, "per_s": round(len(latencies) / wall, 1)}
                )
                raw += [{**run_id, "latency_ms": round(v, 3)} for v in latencies]
                print(
                    f"{model:<18} workers={workers} threads={threads} callers={callers:>2} "
                    f"wait={wait_s * 1000:>2.0f}ms  p50={stats['p50']:>6.2f} "
                    f"p95={stats['p95']:>6.2f} p99={stats['p99']:>6.2f} ms",
                    file=sys.stderr,
                )
            await embedder.aclose()

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"embedding-{stamp}"
    out.mkdir(parents=True)
    with gzip.open(out / "raw.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in raw)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    meta = {
        "benchmark": "embedding",
        "finished_utc": stamp,
        "seed": SEED,
        "queries_per_load": args.queries,
        "warmup_calls": WARMUP_CALLS,
        "texts": "distinct QQP questions, seeded sample (pinned GLUE zip)",
        "models": {name: f"{spec.repo}@{spec.revision}" for name, spec in MODELS.items()},
        "git": git,
        "machine": machine_info(),
        "packages": {p: version(p) for p in ("onnxruntime", "tokenizers", "numpy")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embedding latency under gateway-style load")
    parser.add_argument("--queries", type=int, default=400, help="per load")
    parser.add_argument("--qqp-zip", type=Path, default=Path("data/qqp/QQP-clean.zip"))
    parser.add_argument("--out-dir", default="bench/results")
    print(asyncio.run(run(parser.parse_args(argv))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
