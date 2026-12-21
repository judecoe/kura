"""Baseline gateway overhead on cache misses.

Starts a fake OpenAI-compatible upstream (fixed delay) and the gateway in front
of it, both as real uvicorn processes, then sends the same kind of traffic
(seeded, all-unique prompts, so every gateway request misses) two ways:

  direct:  client -> upstream
  gateway: client -> gateway -> upstream

at each concurrency level. The primary metric is the per-request overhead the
gateway logs itself (total minus backend time); see kura.benchmarking.

Usage: uv run python bench/overhead.py [--levels 1 4 16] [--delay-ms 50]
           [--redis-url redis://127.0.0.1:6379/0]   (default: in-memory exact cache)
           [--semantic [--embed-model bge-small-en-v1.5]]   (default: exact cache only)
           [--fill-index]   (with --semantic: start with a full index, so measured
                             requests search all of it and their writes evict)
Output: bench/results/overhead-<UTC timestamp>/{meta,summary}.json, raw.jsonl, gateway.log
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import IO, Any

import httpx

from kura.benchmarking import Arm, Sample, machine_info, require_all_misses, summarize
from kura.embedding import MODELS

SEED = 20261212
MODEL = "fake-model"
WARMUP_REQUESTS = 200
FILL_CONCURRENCY = 32
FILL_EXTRA = 1.05  # a few writes may fail, so send more than the capacity
DEFAULT_REQUESTS = {1: 500, 4: 1000, 16: 2000}
_VOCAB_TEXT = (
    "how what why when which best way to learn use fix install configure python docker linux "
    "git api cache memory error server database query index thread lock file network test "
    "deploy build version update performance latency model token request response"
)
VOCAB = tuple(_VOCAB_TEXT.split())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def start_server(
    app: str, port: int, env: dict[str, str], log: IO[bytes]
) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable, "-m", "uvicorn", app, "--factory",
        "--host", "127.0.0.1", "--port", str(port),
        "--no-access-log", "--log-level", "warning",
    ]  # fmt: skip
    return subprocess.Popen(cmd, env={**os.environ, **env}, stdout=log, stderr=log)


def wait_healthy(port: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1.0).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"server on port {port} did not become healthy")


def make_bodies(rng: random.Random, tag: str, n: int) -> list[dict[str, Any]]:
    """n unique prompts of ~10 words (QQP's median question length)."""
    return [
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": f"[{tag}-{i}] " + " ".join(rng.choices(VOCAB, k=9))}
            ],
            "temperature": 0,
        }
        for i in range(n)
    ]


async def run_level(
    url: str, bodies: list[dict[str, Any]], concurrency: int
) -> tuple[list[tuple[float, int, httpx.Headers]], float]:
    """Closed loop: `concurrency` workers each send one request at a time."""
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for body in bodies:
        queue.put_nowait(body)
    results: list[tuple[float, int, httpx.Headers]] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:

        async def worker() -> None:
            while True:
                try:
                    body = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                start = time.perf_counter()
                try:
                    response = await client.post(url, json=body)
                    status, headers = response.status_code, response.headers
                except httpx.HTTPError:
                    status, headers = 0, httpx.Headers()
                results.append(((time.perf_counter() - start) * 1000, status, headers))

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - start
    return results, wall


def read_gateway_log(log_path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Request events by request ID, plus how many cache operations failed. The
    count includes background writes, which belong to no single request."""
    requests: dict[str, dict[str, Any]] = {}
    cache_failures = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("logger") == "kura.request" and event.get("overhead_ms") is not None:
            requests[event["request_id"]] = event
        elif event.get("logger") == "kura.cache":
            cache_failures += 1
    return requests, cache_failures


def with_log_fields(sample: Sample, event: dict[str, Any] | None) -> Sample:
    if event is None:
        return sample
    return replace(
        sample,
        internal_overhead_ms=event["overhead_ms"],
        cache_errors=tuple(event["cache_errors"]),
    )


def require_full_index(sent: int, log_path: Path, capacity: int) -> int:
    """How many entries the fill stored at least. Raises if that isn't enough."""
    # Each logged failure costs at most one entry, whichever operation it was.
    stored = sent - read_gateway_log(log_path)[1]
    if stored < capacity:
        raise RuntimeError(f"only {stored} entries stored, capacity is {capacity}")
    return stored


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    # bench/results is excluded so a run's own output doesn't mark the tree dirty.
    status = git("status", "--porcelain", "--", ".", ":(exclude)bench/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status)}


async def run(args: argparse.Namespace) -> Path:
    rng = random.Random(SEED)
    git = git_state()  # before writing anything
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"overhead-{stamp}"
    out.mkdir(parents=True)

    up_port, gw_port = free_port(), free_port()
    up_log = (out / "upstream.log").open("wb")
    gw_log = (out / "gateway.log").open("wb")
    upstream = start_server(
        "kura.testing.fake_upstream:create_app", up_port,
        {"KURA_FAKE_UPSTREAM_DELAY_S": str(args.delay_ms / 1000)}, up_log,
    )  # fmt: skip
    gateway_env = {
        "KURA_BACKEND": "local",
        "KURA_LOCAL_BASE_URL": f"http://127.0.0.1:{up_port}/v1",
        # A new identity is a new namespace, so entries that an earlier run left in
        # Redis can't turn this run's misses into hits.
        "KURA_MODELS": json.dumps({MODEL: f"fake:fake-model@{stamp}"}),
        "KURA_CACHE_MODE": "exact",
        "KURA_BACKEND_TIMEOUT_S": "30",
    }
    if args.semantic:
        gateway_env |= {
            "KURA_CACHE_MODE": "semantic",
            # Every request still embeds and searches, but no two prompts are
            # similar enough to hit, so all of them are misses.
            "KURA_SEMANTIC_THRESHOLD": "1.0",
            "KURA_EMBED_MODEL": args.embed_model,
            "KURA_EMBED_WORKERS": str(args.embed_workers),
            "KURA_EMBED_THREADS": str(args.embed_threads),
            "KURA_SEMANTIC_CAPACITY": str(args.semantic_capacity),
        }
    if args.redis_url:
        gateway_env["KURA_REDIS_URL"] = args.redis_url
    gateway = start_server("kura.api.app:create_app", gw_port, gateway_env, gw_log)
    urls: dict[Arm, str] = {
        "direct": f"http://127.0.0.1:{up_port}/v1/chat/completions",
        "gateway": f"http://127.0.0.1:{gw_port}/v1/chat/completions",
    }
    samples: list[Sample] = []
    wall_s: dict[tuple[Arm, int], float] = {}
    try:
        wait_healthy(up_port)
        wait_healthy(gw_port)
        for name, url in urls.items():
            await run_level(url, make_bodies(rng, f"warmup-{name}", WARMUP_REQUESTS), 16)
        if args.fill_index:
            n = int(args.semantic_capacity * FILL_EXTRA)
            await run_level(urls["gateway"], make_bodies(rng, "fill", n), FILL_CONCURRENCY)
            await asyncio.sleep(0.5)  # background writes
            stored = require_full_index(n, out / "gateway.log", args.semantic_capacity)
            print(f"index filled ({stored} stored)", file=sys.stderr)
        for level in args.levels:
            n = DEFAULT_REQUESTS.get(level, 1000)
            arm: Arm
            for arm in ("direct", "gateway"):
                results, wall = await run_level(
                    urls[arm], make_bodies(rng, f"{arm}-c{level}", n), level
                )
                wall_s[(arm, level)] = wall
                for latency, status, headers in results:
                    samples.append(
                        Sample(arm, level, round(latency, 3), status,
                               headers.get("x-kura-request-id"), None, headers.get("x-kura-cache"))
                    )  # fmt: skip
                print(f"c={level:>3} {arm:<7} n={n} wall={wall:.1f}s", file=sys.stderr)
    finally:
        for proc in (gateway, upstream):
            proc.terminate()
            proc.wait(timeout=10)
        up_log.close()
        gw_log.close()

    events, cache_failures = read_gateway_log(out / "gateway.log")
    samples = [with_log_fields(s, events.get(s.request_id or "")) for s in samples]
    with (out / "raw.jsonl").open("w") as f:
        for s in samples:
            f.write(json.dumps(asdict(s)) + "\n")
    summary = summarize(samples, wall_s)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    meta = {
        "benchmark": "overhead",
        "started_utc": stamp,
        "seed": SEED,
        "upstream_delay_ms": args.delay_ms,
        "levels": args.levels,
        "requests_per_level": {lvl: DEFAULT_REQUESTS.get(lvl, 1000) for lvl in args.levels},
        "warmup_requests_per_arm": WARMUP_REQUESTS,
        "workload": "unique prompts (all cache misses), ~10 words, temperature 0",
        "gateway": {
            "exact_cache": "redis" if args.redis_url else "in-memory",
            "semantic_cache": args.semantic,
            "workers": 1,
            "index_filled_first": args.fill_index,
            **gateway_env,
        },
        "cache_failures_logged": cache_failures,  # whole run: warm-up and writes too
        "git": git,
        "machine": machine_info(),
        "packages": {
            p: version(p)
            for p in (
                "fastapi",
                "starlette",
                "uvicorn",
                "httpx",
                "pydantic",
                "redis",
                "faiss-cpu",
                "onnxruntime",
                "tokenizers",
            )
        },
        "notes": "Client, gateway and upstream share one machine. overhead_ms is timed "
        "in-app by RequestLogMiddleware (request entry to last response byte handed to "
        "the server) minus backend time; it excludes uvicorn HTTP parsing, socket I/O "
        "and the log write itself. client_percentile_difference_ms includes them.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    compress_raw(out)
    require_all_misses(samples)  # after saving, so a bad run can be inspected
    return out


def compress_raw(out: Path) -> None:
    """Keep raw files complete but gzipped; drop the upstream log if empty."""
    for name in ("raw.jsonl", "gateway.log"):
        path = out / name
        with path.open("rb") as src, gzip.open(path.with_name(name + ".gz"), "wb", 9) as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
    upstream = out / "upstream.log"
    if upstream.stat().st_size == 0:
        upstream.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline gateway overhead on cache misses")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--delay-ms", type=float, default=50.0)
    parser.add_argument("--redis-url", help="use Redis for the exact cache")
    parser.add_argument("--semantic", action="store_true", help="turn on the semantic cache")
    parser.add_argument("--embed-model", choices=list(MODELS), default="all-MiniLM-L6-v2")
    parser.add_argument("--embed-workers", type=int, default=2)
    parser.add_argument("--embed-threads", type=int, default=3)
    parser.add_argument("--semantic-capacity", type=int, default=10_000)
    parser.add_argument("--fill-index", action="store_true", help="start with a full index")
    parser.add_argument("--out-dir", default="bench/results")
    args = parser.parse_args(argv)
    if args.fill_index and not args.semantic:
        parser.error("--fill-index needs --semantic")
    out = asyncio.run(run(args))
    print(out)
    print((out / "summary.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
