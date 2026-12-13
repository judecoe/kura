"""Embedding latency for the candidate models and runtimes, used the way the gateway would.

Each query is embedded alone (request batching is out of scope) on a thread
pool, from `concurrency` asyncio callers at once, the way a semantic lookup
would run off the event loop. Per-call latency runs from submission to vector,
so it includes time queued behind other requests. That is what a request
actually waits.

Also checks that the torch and ONNX builds of each model agree (cosine of
their vectors and the difference in pairwise similarity), since a threshold
tuned on one runtime is only valid on the other if they do.

Needs the optional group: uv sync --group embed-bench
Usage:  uv run python bench/embedding.py [--queries 400]
Output: bench/results/embedding-<UTC timestamp>/{meta,summary}.json, raw.jsonl.gz
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from kura.benchmarking import latency_summary
from kura.datasets.qqp import read_labeled_pairs, sample_questions, verify_checksum

SEED = 20261212
MODELS = {
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}
RUNTIMES = ("torch", "onnx")
WORKERS = (1, 4)
LEVELS = (1, 4, 16)
WARMUP_CALLS = 50
AGREEMENT_PAIRS = 300
RAW_KEYS = ("model", "runtime", "workers", "concurrency")

Vector = npt.NDArray[np.float32]
EmbedFn = Callable[[str], Vector]


def _normalize(v: npt.NDArray[Any]) -> Vector:
    out: Vector = np.asarray(v, dtype=np.float32)
    norm = np.float32(np.linalg.norm(out))
    return out / norm if norm else out


def load_embedder(runtime: str, model_id: str) -> EmbedFn:
    """A function embedding one text into a unit vector."""
    if runtime == "torch":
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(model_id, device="cpu")

        def embed_torch(text: str) -> Vector:
            out = st.encode([text], normalize_embeddings=True, show_progress_bar=False)
            return _normalize(out[0])

        return embed_torch

    from fastembed import TextEmbedding

    fe = TextEmbedding(model_id)

    def embed_onnx(text: str) -> Vector:
        return _normalize(next(iter(fe.embed([text]))))

    return embed_onnx


async def measure(
    embed: EmbedFn, texts: list[str], concurrency: int, executor: ThreadPoolExecutor
) -> tuple[list[float], float]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue()
    for t in texts:
        queue.put_nowait(t)
    latencies: list[float] = []

    async def caller() -> None:
        while True:
            try:
                text = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            start = time.perf_counter()
            await loop.run_in_executor(executor, embed, text)
            latencies.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(caller() for _ in range(concurrency)))
    return latencies, time.perf_counter() - start


def dist_size_mb(names: list[str]) -> float | None:
    """Installed size of the given distributions, in MB (None if any is missing)."""
    total = 0
    for name in names:
        try:
            files = distribution(name).files or []
        except PackageNotFoundError:
            return None
        for f in files:
            path = Path(str(f.locate()))
            if path.is_file():
                total += path.stat().st_size
    return round(total / 1e6, 1)


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    status = git("status", "--porcelain", "--", ".", ":(exclude)bench/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embedding latency under gateway-style concurrency"
    )
    parser.add_argument("--queries", type=int, default=400, help="per concurrency level")
    parser.add_argument("--qqp-zip", type=Path, default=Path("data/qqp/QQP-clean.zip"))
    parser.add_argument("--out-dir", default="bench/results")
    args = parser.parse_args(argv)

    git = git_state()
    verify_checksum(args.qqp_zip)
    pairs = read_labeled_pairs(args.qqp_zip)
    n_needed = WARMUP_CALLS + args.queries * len(LEVELS)
    texts = sample_questions(pairs, n_needed, seed=SEED)
    warmup, measured = texts[:WARMUP_CALLS], texts[WARMUP_CALLS:]
    pair_rng = np.random.default_rng(SEED)
    agreement_pairs = [
        pairs[i] for i in pair_rng.choice(len(pairs), AGREEMENT_PAIRS, replace=False)
    ]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"embedding-{stamp}"
    out.mkdir(parents=True)
    raw_rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    agreement: dict[str, Any] = {}

    for model_name, model_id in MODELS.items():
        embedders: dict[str, EmbedFn] = {}
        for runtime in RUNTIMES:
            t = time.perf_counter()
            embed = load_embedder(runtime, model_id)
            load_s = time.perf_counter() - t
            embedders[runtime] = embed
            dim = len(embed("dimension probe"))
            for workers in WORKERS:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    asyncio.run(measure(embed, warmup, 4, executor))
                    for i, level in enumerate(LEVELS):
                        chunk = measured[i * args.queries : (i + 1) * args.queries]
                        lat, wall = asyncio.run(measure(embed, chunk, level, executor))
                        summary_ms = latency_summary(lat)
                        row: dict[str, Any] = {
                            "model": model_name,
                            "runtime": runtime,
                            "workers": workers,
                            "concurrency": level,
                            "dim": dim,
                            "load_s": round(load_s, 2),
                            "latency_ms": summary_ms,
                            "throughput_per_s": round(len(lat) / wall, 1),
                        }
                        results.append(row)
                        for v in lat:
                            raw_rows.append(
                                {**{k: row[k] for k in RAW_KEYS}, "latency_ms": round(v, 3)}
                            )
                        p = summary_ms
                        print(
                            f"{model_name:<18} {runtime:<5} workers={workers} c={level:>2}  "
                            f"p50={p['p50']:>7.2f}  p95={p['p95']:>7.2f}  p99={p['p99']:>7.2f} ms  "
                            f"{row['throughput_per_s']:>6.1f}/s",
                            file=sys.stderr,
                        )

        # Runtime agreement: same text -> same vector? same pair -> same similarity?
        texts_a = [p.question1 for p in agreement_pairs]
        texts_b = [p.question2 for p in agreement_pairs]
        vec = {
            rt: ([embedders[rt](t) for t in texts_a], [embedders[rt](t) for t in texts_b])
            for rt in RUNTIMES
        }
        self_cos = [
            float(np.dot(x, y)) for x, y in zip(vec["torch"][0], vec["onnx"][0], strict=True)
        ]
        sim = {rt: [float(np.dot(x, y)) for x, y in zip(*vec[rt], strict=True)] for rt in RUNTIMES}
        sim_diff = [abs(a - b) for a, b in zip(sim["torch"], sim["onnx"], strict=True)]
        agreement[model_name] = {
            "texts": len(texts_a),
            "torch_vs_onnx_vector_cosine_min": round(min(self_cos), 6),
            "torch_vs_onnx_vector_cosine_mean": round(sum(self_cos) / len(self_cos), 6),
            "pair_similarity_abs_diff_max": round(max(sim_diff), 6),
            "pair_similarity_abs_diff_mean": round(sum(sim_diff) / len(sim_diff), 6),
        }
    with gzip.open(out / "raw.jsonl.gz", "wt") as raw:
        raw.writelines(json.dumps(r) + "\n" for r in raw_rows)

    import onnxruntime
    import torch

    summary = {"latency": results, "runtime_agreement": agreement}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    meta = {
        "benchmark": "embedding",
        "started_utc": stamp,
        "seed": SEED,
        "queries_per_level": args.queries,
        "warmup_calls": WARMUP_CALLS,
        "texts": "distinct QQP questions, seeded sample (pinned GLUE zip)",
        "models": MODELS,
        "device": "cpu (no MPS/GPU, to match a Linux container)",
        "query_instruction": "none (query-to-query similarity is symmetric)",
        "threads": {"torch_intra_op": torch.get_num_threads(), "onnxruntime": "library default"},
        "install_size_mb": {
            "torch_stack": dist_size_mb(
                ["torch", "transformers", "sentence-transformers", "tokenizers", "safetensors"]
            ),
            "onnx_stack": dist_size_mb(["onnxruntime", "fastembed", "tokenizers"]),
        },
        "git": git,
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "sentence-transformers",
                "transformers",
                "onnxruntime",
                "fastembed",
                "numpy",
            )
        },
        "onnxruntime_version": onnxruntime.__version__,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out)
    print(json.dumps(agreement, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
