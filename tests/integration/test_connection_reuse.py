"""The gateway under 64 concurrent requests, over real sockets.

It used to open a connection for most backend calls and after every timed-out Redis
lookup. A closed connection holds its port for a while, so a long run used up every
port and requests failed. Running out takes about 10,000 requests, so these tests
count connections instead of waiting for that.
"""

import asyncio

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from kura.api.app import create_app
from kura.backends.fake import FakeBackend
from kura.backends.openai_compat import MAX_CONNECTIONS
from kura.config import Settings
from kura.schemas import ChatCompletionRequest
from kura.testing.harness import run_level
from tests.helpers import chat_request
from tests.serving import serve

pytestmark = pytest.mark.anyio

CONCURRENCY = 64
REQUESTS = 1500


def upstream(ports: set[int], delay_s: float = 0.02) -> FastAPI:
    """A backend that records which client port each request came from."""
    app = FastAPI()
    backend = FakeBackend(delay_s=delay_s)

    @app.post("/v1/chat/completions")
    async def chat_completions(http_request: Request) -> JSONResponse:
        assert http_request.client is not None
        ports.add(http_request.client.port)
        request = ChatCompletionRequest.model_validate_json(await http_request.body())
        return JSONResponse((await backend.complete(request)).model_dump(mode="json"))

    return app


async def test_64_concurrent_requests_all_succeed_and_reuse_connections(redis_url: str) -> None:
    ports: set[int] = set()
    async with Redis.from_url(redis_url) as raw, serve(upstream(ports)) as upstream_url:
        settings = Settings(
            backend="local",
            local_base_url=f"{upstream_url}/v1",
            models={"fake-model": "fake:connection-reuse"},
            redis_url=redis_url,
            cache_ttl_s=1,
            log_level="ERROR",
        )
        async with serve(create_app(settings)) as gateway_url:
            before = int((await raw.info("stats"))["total_connections_received"])
            bodies = [chat_request(f"question {i % 1000}") for i in range(REQUESTS)]
            url = f"{gateway_url}/v1/chat/completions"
            results, _ = await run_level(url, bodies, CONCURRENCY)
            opened = int((await raw.info("stats"))["total_connections_received"]) - before
    assert [status for _, status, _ in results] == [200] * REQUESTS
    assert len(ports) <= MAX_CONNECTIONS
    assert opened <= 80  # up to 64, plus the container health check connecting every second


async def test_requests_past_the_connection_limit_wait_instead_of_failing() -> None:
    ports: set[int] = set()
    async with serve(upstream(ports, delay_s=0.5)) as upstream_url:
        settings = Settings(backend="local", local_base_url=f"{upstream_url}/v1", cache_mode="none")
        async with (
            serve(create_app(settings)) as gateway_url,
            httpx.AsyncClient(limits=httpx.Limits(max_connections=None), timeout=30) as client,
        ):
            url = f"{gateway_url}/v1/chat/completions"

            async def send(i: int) -> httpx.Response:
                # macOS refuses connections once 128 wait to be accepted, so the 200
                # arrive over 60 ms. The slow backend keeps them all in progress at once.
                await asyncio.sleep(i // 50 * 0.02)
                return await client.post(url, json=chat_request(f"q{i}"))

            responses = await asyncio.gather(*(send(i) for i in range(200)))
    assert {r.status_code for r in responses} == {200}
    assert len(ports) == MAX_CONNECTIONS  # the limit was reached, and held
