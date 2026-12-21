"""The full request lifecycle with Redis as the exact-match cache."""

import uuid

import pytest

from kura.api.app import create_app
from kura.backends.fake import FakeBackend
from kura.config import Settings
from tests.helpers import chat_request, redis_cache
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"


async def test_miss_then_exact_hit(redis_url: str, request_logs: LogCapture) -> None:
    backend = FakeBackend()
    cache = redis_cache(redis_url)
    app = make_app(backend, cache, cache_timeout_s=1.0)
    async for client in client_for(app):
        miss = await client.post(URL, json=chat_request())
        await app.state.gateway.drain()
        hit = await client.post(URL, json=chat_request())
    await cache.aclose()

    assert miss.headers["x-kura-cache"] == "miss"
    assert hit.headers["x-kura-cache"] == "exact_hit"
    assert backend.calls == 1
    assert hit.json()["choices"] == miss.json()["choices"]
    assert hit.json()["usage"] == miss.json()["usage"]
    assert hit.json()["id"] != miss.json()["id"]
    assert request_logs.last["billed"] is False
    assert request_logs.last["cache_errors"] == []


async def test_cache_survives_a_gateway_restart(redis_url: str) -> None:
    """Settings alone build the Redis cache, and a second process finds the
    first one's entry. The unique prompt keeps this off the shared keys."""
    settings = Settings(backend="fake", redis_url=redis_url, cache_timeout_s=1.0, cache_ttl_s=30)
    body = chat_request(f"restart test {uuid.uuid4().hex}")
    outcomes = []
    for _ in range(2):
        app = create_app(settings, backend=FakeBackend())
        async with app.router.lifespan_context(app):
            async for client in client_for(app):
                response = await client.post(URL, json=body)
                outcomes.append(response.headers["x-kura-cache"])
    assert outcomes == ["miss", "exact_hit"]


async def test_redis_down_serves_every_request_from_the_backend(
    unused_tcp_port: int, request_logs: LogCapture
) -> None:
    backend = FakeBackend()
    settings = Settings(backend="fake", redis_url=f"redis://127.0.0.1:{unused_tcp_port}/0")
    app = create_app(settings, backend=backend)
    async with app.router.lifespan_context(app):
        async for client in client_for(app):
            for _ in range(2):
                response = await client.post(URL, json=chat_request())
                assert response.status_code == 200
                assert response.headers["x-kura-cache"] == "miss"
    assert backend.calls == 2
    for event in request_logs.events[-2:]:
        [failure] = event["cache_errors"]
        assert failure.startswith("exact_get:")
