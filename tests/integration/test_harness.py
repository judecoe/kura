import gzip
from pathlib import Path

import pytest

from kura.testing.harness import (
    MODEL,
    free_port,
    gzip_file,
    read_gateway_log,
    run_level,
    start_server,
    wait_healthy,
)

pytestmark = pytest.mark.anyio


async def test_load_generator_keeps_results_in_request_order(tmp_path: Path) -> None:
    port = free_port()
    good = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    bodies = [good, {**good, "stream": True}, good, {**good, "stream": True}]  # stream: 400
    log_path = tmp_path / "gateway.log"
    with log_path.open("wb") as log:
        server = start_server("kura.api.app:create_app", port, {"KURA_BACKEND": "fake"}, log)
        try:
            wait_healthy(port)
            results, wall = await run_level(
                f"http://127.0.0.1:{port}/v1/chat/completions", bodies, concurrency=2
            )
        finally:
            server.terminate()
            server.wait(timeout=10)
    assert [status for _, status, _ in results] == [200, 400, 200, 400]
    assert all(latency > 0 for latency, _, _ in results)
    assert wall > 0
    events, cache_failures = read_gateway_log(log_path)
    assert set(events) == {headers["x-kura-request-id"] for _, _, headers in results}
    assert cache_failures == 0


async def test_a_dead_server_gives_status_0() -> None:
    results, _ = await run_level(f"http://127.0.0.1:{free_port()}/", [{}], concurrency=1)
    assert results[0][1] == 0


def test_gateway_log_keeps_requests_without_an_overhead(tmp_path: Path) -> None:
    log = tmp_path / "gateway.log"
    log.write_text(
        '{"logger": "kura.request", "request_id": "a", "overhead_ms": null}\n'
        "not json\n"
        '{"logger": "kura.cache", "stage": "exact_put"}\n'
    )
    events, cache_failures = read_gateway_log(log)
    assert list(events) == ["a"]  # a coalesced request
    assert cache_failures == 1


def test_gzip_file_replaces_the_original(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text("x\n")
    gzip_file(path)
    assert not path.exists()
    assert gzip.decompress((tmp_path / "raw.jsonl.gz").read_bytes()) == b"x\n"
