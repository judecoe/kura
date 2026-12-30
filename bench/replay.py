"""Replay the workload streams with no cache and with the exact cache.

Each stream (kura.workload: low, medium and high repetition) is sent three ways:

  direct:   client -> fake upstream
  no_cache: client -> gateway (KURA_CACHE_MODE=none) -> fake upstream
  exact:    client -> gateway with the Redis exact cache -> fake upstream

Every arm starts new server processes and uses its own cache namespace, so each
one starts cold. The run fails if the cache serves more requests than the stream
repeats.

Usage:  uv run python bench/replay.py [--concurrency 16] [--delay-ms 50]
            (needs Redis, `make redis`, and the QQP zip in data/qqp/)
Output: bench/results/replay-<UTC timestamp>/{meta,summary}.json, raw.jsonl.gz and
        one gzipped gateway log per gateway arm. No question text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_args

import redis

from kura.benchmarking import git_state, machine_info
from kura.datasets.qqp import read_labeled_pairs, verify_checksum
from kura.replay import ReplayArm, ReplaySample, require_possible_hits, summarize_arm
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
from kura.tune.pairs import from_qqp
from kura.workload import (
    CATALOG_SIZE,
    LEVELS,
    PARAPHRASE_SHARE,
    REQUESTS,
    SEED,
    Query,
    build_catalog,
    describe,
    generate,
)

WARMUP_REQUESTS = 200
WARMUP_CONCURRENCY = 16


def gateway_env(
    arm: ReplayArm, upstream_port: int, redis_url: str, identity: str
) -> dict[str, str]:
    env = {
        "KURA_BACKEND": "local",
        "KURA_LOCAL_BASE_URL": f"http://127.0.0.1:{upstream_port}/v1",
        "KURA_MODELS": json.dumps({MODEL: identity}),
        "KURA_CACHE_MODE": "exact" if arm == "exact" else "none",
        "KURA_BACKEND_TIMEOUT_S": "30",
    }
    return env | {"KURA_REDIS_URL": redis_url} if arm == "exact" else env


async def replay(
    stream: Sequence[Query],
    *,
    level: str,
    concurrency: int,
    arm: ReplayArm,
    delay_ms: float,
    redis_url: str,
    stamp: str,
    out: Path,
) -> tuple[list[ReplaySample], float, int]:
    """Run one arm on one stream: samples, wall seconds, and how many cache
    operations failed (background writes and warm-up included)."""
    name = f"{level}-c{concurrency}-{arm}"
    up_log, gw_log = out / f"upstream-{name}.log", out / f"gateway-{name}.log"
    up_port, port = free_port(), free_port()
    servers = []
    with up_log.open("wb") as up_file, gw_log.open("wb") as gw_file:
        try:
            delay = {"KURA_FAKE_UPSTREAM_DELAY_S": str(delay_ms / 1000)}
            upstream_app = "kura.testing.fake_upstream:create_app"
            servers.append(start_server(upstream_app, up_port, delay, up_file))
            wait_healthy(up_port)
            if arm == "direct":
                port = up_port
            else:
                # The identity is part of the namespace, so this arm can't see
                # entries that another arm or run left in Redis.
                env = gateway_env(arm, up_port, redis_url, f"fake:{MODEL}@{stamp}-{name}")
                servers.append(start_server("kura.api.app:create_app", port, env, gw_file))
                wait_healthy(port)
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            warmup = make_bodies(random.Random(SEED), "warmup", WARMUP_REQUESTS)
            await run_level(url, warmup, WARMUP_CONCURRENCY)
            bodies: list[dict[str, Any]] = [
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": q.prompt}],
                    "temperature": 0,
                }
                for q in stream
            ]
            results, wall = await run_level(url, bodies, concurrency)
        finally:
            for server in reversed(servers):
                server.terminate()
                server.wait(timeout=10)

    events, cache_failures = read_gateway_log(gw_log)
    samples = []
    for query, (latency, status, headers) in zip(stream, results, strict=True):
        event = events.get(headers.get("x-kura-request-id", ""), {})
        samples.append(
            ReplaySample(
                level=level,
                concurrency=concurrency,
                arm=arm,
                pair_id=query.pair_id,
                paraphrased=query.paraphrased,
                latency_ms=round(latency, 3),
                status=status,
                outcome=headers.get("x-kura-cache"),
                overhead_ms=event.get("overhead_ms"),
                cache_errors=tuple(event.get("cache_errors", ())),
            )
        )
    for log in (up_log, gw_log):
        if log.stat().st_size:
            gzip_file(log)
        else:
            log.unlink()
    return samples, wall, cache_failures


async def run(args: argparse.Namespace, stamp: str, out: Path) -> None:
    git = git_state()  # before writing anything
    verify_checksum(args.qqp)
    catalog = build_catalog(from_qqp(read_labeled_pairs(args.qqp)), size=CATALOG_SIZE, seed=SEED)

    rows: list[dict[str, Any]] = []
    streams: dict[str, Any] = {}
    problems: list[str] = []
    with (out / "raw.jsonl").open("w", encoding="utf-8") as raw:
        for level in args.levels:
            stream = generate(
                catalog,
                requests=args.requests,
                exponent=LEVELS[level],
                paraphrase_share=PARAPHRASE_SHARE,
                seed=SEED,
            )
            stats = describe(stream)
            streams[level] = {"exponent": LEVELS[level], **asdict(stats)}
            for concurrency in args.concurrency:
                for arm in get_args(ReplayArm.__value__):
                    samples, wall, cache_failures = await replay(
                        stream,
                        level=level,
                        concurrency=concurrency,
                        arm=arm,
                        delay_ms=args.delay_ms,
                        redis_url=args.redis_url,
                        stamp=stamp,
                        out=out,
                    )
                    raw.writelines(json.dumps(asdict(s)) + "\n" for s in samples)
                    row = {"level": level, "concurrency": concurrency, "arm": arm}
                    row |= summarize_arm(samples, stats, wall)
                    rows.append(row | {"cache_failures_logged": cache_failures})
                    try:
                        require_possible_hits(samples, stats)
                    except ValueError as exc:
                        problems.append(f"{level} c={concurrency} {arm}: {exc}")
                    print(f"{level} c={concurrency} {arm} wall={wall:.1f}s", file=sys.stderr)
    gzip_file(out / "raw.jsonl")
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    meta = {
        "benchmark": "replay",
        "started_utc": stamp,
        "seed": SEED,
        "catalog_size": CATALOG_SIZE,
        "paraphrase_share": PARAPHRASE_SHARE,
        "streams": streams,
        "upstream_delay_ms": args.delay_ms,
        "concurrency": args.concurrency,
        "warmup_requests_per_arm": WARMUP_REQUESTS,
        "exact_cache": "redis",
        "problems": problems,
        "git": git,
        "machine": machine_info(),
        "packages": {p: version(p) for p in ("fastapi", "uvicorn", "httpx", "pydantic", "redis")},
        "notes": "Client, gateway, upstream and Redis share one machine. The upstream "
        "waits a fixed time and returns a short fake answer, so latency and throughput "
        "gains from hits scale with that delay and are not savings on a real model.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if problems:  # after saving, so a bad run can be inspected
        raise RuntimeError("; ".join(problems))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--levels", nargs="+", choices=list(LEVELS), default=list(LEVELS))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[16])
    parser.add_argument("--requests", type=int, default=REQUESTS)
    parser.add_argument("--delay-ms", type=float, default=50.0)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--qqp", type=Path, default=Path("data/qqp/QQP-clean.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path("bench/results"))
    args = parser.parse_args(argv)
    # The gateway fails open, so without this a missing Redis would only show up
    # as a hit rate near zero.
    with redis.Redis.from_url(args.redis_url) as client:
        client.ping()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out: Path = args.out_dir / f"replay-{stamp}"
    out.mkdir(parents=True)
    asyncio.run(run(args, stamp, out))
    print(out)
    print((out / "summary.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
