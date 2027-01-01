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
           [--compose]   (gateway, upstream and Redis in Docker Compose; the client
                          stays outside. Keeps the downloaded model in a volume)
Output: bench/results/overhead-<UTC timestamp>/{meta,summary}.json, raw.jsonl, gateway.log
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from kura.benchmarking import Arm, Sample, git_state, machine_info, require_all_misses, summarize
from kura.embedding import MODELS
from kura.testing.compose import ComposeProject
from kura.testing.harness import (
    MODEL,
    free_port,
    gzip_file,
    make_bodies,
    read_gateway_log,
    run_level,
    start_server,
    wait_healthy,
)

SEED = 20261212
WARMUP_REQUESTS = 200
COMPOSE_PROJECT = "kura-bench"
COMPOSE_FILES = ("compose.yaml", "bench/compose.overhead.yaml")
FILL_CONCURRENCY = 32
FILL_EXTRA = 1.05  # a few writes may fail, so send more than the capacity
DEFAULT_REQUESTS = {1: 500, 4: 1000, 16: 2000}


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


@dataclass(frozen=True)
class Servers:
    """The upstream and the gateway, ready for requests."""

    upstream_port: int
    gateway_port: int
    save_log: Callable[[], None]  # brings <out>/gateway.log up to date


@contextmanager
def native_servers(args: argparse.Namespace, env: dict[str, str], out: Path) -> Iterator[Servers]:
    """Real uvicorn processes. Adds its own settings to `env`, so meta.json has them."""
    up_port, gw_port = free_port(), free_port()
    env |= {"KURA_BACKEND": "local", "KURA_LOCAL_BASE_URL": f"http://127.0.0.1:{up_port}/v1"}
    if args.redis_url:
        env["KURA_REDIS_URL"] = args.redis_url
    with (out / "upstream.log").open("wb") as up_log, (out / "gateway.log").open("wb") as gw_log:
        upstream = start_server(
            "kura.testing.fake_upstream:create_app", up_port,
            {"KURA_FAKE_UPSTREAM_DELAY_S": str(args.delay_ms / 1000)}, up_log,
        )  # fmt: skip
        gateway = start_server("kura.api.app:create_app", gw_port, env, gw_log)
        try:
            wait_healthy(up_port)
            wait_healthy(gw_port)
            yield Servers(up_port, gw_port, save_log=lambda: None)  # written as it runs
        finally:
            for proc in (gateway, upstream):
                proc.terminate()
                proc.wait(timeout=10)


@contextmanager
def compose_servers(args: argparse.Namespace, env: dict[str, str], out: Path) -> Iterator[Servers]:
    """The image and compose.yaml that ship, as their own Compose project."""
    up_port = free_port()
    ports_and_delay = {
        "KURA_UPSTREAM_PORT": str(up_port),
        "KURA_FAKE_UPSTREAM_DELAY_S": str(args.delay_ms / 1000),
    }
    stack = ComposeProject(COMPOSE_PROJECT, env=env | ports_and_delay, files=COMPOSE_FILES)

    def save_log() -> None:
        text = stack.output("logs", "--no-color", "--no-log-prefix", "gateway")
        (out / "gateway.log").write_text(text, encoding="utf-8")

    try:
        stack.run("up", "--build", "-d", "--wait")
        yield Servers(up_port, stack.port, save_log)
    finally:
        try:
            save_log()
        finally:
            stack.run("down")  # not --volumes: the next run needs the model


def docker_info() -> dict[str, Any]:
    """What Docker may use. On macOS and Windows that is a VM, not the whole machine."""
    cmd = ["docker", "info", "--format", "{{json .}}"]
    info = json.loads(subprocess.run(cmd, check=True, capture_output=True).stdout)
    return {k: info[k] for k in ("ServerVersion", "OperatingSystem", "NCPU", "MemTotal")}


async def run(args: argparse.Namespace) -> Path:
    rng = random.Random(SEED)
    git = git_state()  # before writing anything
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"overhead-{stamp}"
    out.mkdir(parents=True)

    gateway_env = {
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
    samples: list[Sample] = []
    wall_s: dict[tuple[Arm, int], float] = {}
    servers_for = compose_servers if args.compose else native_servers
    with servers_for(args, gateway_env, out) as servers:
        urls: dict[Arm, str] = {
            "direct": f"http://127.0.0.1:{servers.upstream_port}/v1/chat/completions",
            "gateway": f"http://127.0.0.1:{servers.gateway_port}/v1/chat/completions",
        }
        for name, url in urls.items():
            await run_level(url, make_bodies(rng, f"warmup-{name}", WARMUP_REQUESTS), 16)
        if args.fill_index:
            n = int(args.semantic_capacity * FILL_EXTRA)
            await run_level(urls["gateway"], make_bodies(rng, "fill", n), FILL_CONCURRENCY)
            await asyncio.sleep(0.5)  # background writes
            servers.save_log()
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
            "exact_cache": "redis" if args.redis_url or args.compose else "in-memory",
            "semantic_cache": args.semantic,
            "workers": 1,
            "index_filled_first": args.fill_index,
            **gateway_env,
        },
        "cache_failures_logged": cache_failures,  # whole run: warm-up and writes too
        "git": git,
        "machine": machine_info(),
        "docker": docker_info() if args.compose else None,  # None: everything ran natively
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
        "notes": "Client, gateway and upstream share one machine. With Compose, the servers "
        "run in containers built from the same uv.lock as `packages`. overhead_ms is timed "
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
        gzip_file(out / name)
    upstream = out / "upstream.log"
    if upstream.exists() and upstream.stat().st_size == 0:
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
    parser.add_argument("--compose", action="store_true", help="run the stack in Docker Compose")
    parser.add_argument("--out-dir", default="bench/results")
    args = parser.parse_args(argv)
    if args.fill_index and not args.semantic:
        parser.error("--fill-index needs --semantic")
    if args.compose and args.redis_url:
        parser.error("--compose runs its own Redis, so it can't take --redis-url")
    out = asyncio.run(run(args))
    print(out)
    print((out / "summary.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
