"""Shared by the gateway benchmarks: real server processes and a load generator."""

from __future__ import annotations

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
from pathlib import Path
from typing import IO, Any

import httpx

MODEL = "fake-model"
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
    return subprocess.Popen(cmd, env={**os.environ, **env}, stdout=log, stderr=log)  # noqa: S603 - fixed command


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
    """Closed loop: `concurrency` workers each send one request at a time.

    Returns (latency in ms, status, headers) per request, in the order of `bodies`,
    and the wall-clock seconds. Status 0 means the request got no response."""
    queue: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue()
    for item in enumerate(bodies):
        queue.put_nowait(item)
    results = [(0.0, 0, httpx.Headers())] * len(bodies)

    async def worker() -> None:
        # One client each. A shared client's pool scans all its connections on every
        # request: with 64 it managed about 105 requests/s, against 911 this way.
        async with httpx.AsyncClient(timeout=30.0) as client:
            while True:
                try:
                    i, body = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                start = time.perf_counter()
                try:
                    response = await client.post(url, json=body)
                    status, headers = response.status_code, response.headers
                except httpx.HTTPError:
                    status, headers = 0, httpx.Headers()
                results[i] = ((time.perf_counter() - start) * 1000, status, headers)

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
        if event.get("logger") == "kura.request":
            requests[event["request_id"]] = event
        elif event.get("logger") == "kura.cache":
            cache_failures += 1
    return requests, cache_failures


def gzip_file(path: Path) -> None:
    """Replace `path` with `path`.gz."""
    with path.open("rb") as src, gzip.open(path.with_name(path.name + ".gz"), "wb", 9) as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()
