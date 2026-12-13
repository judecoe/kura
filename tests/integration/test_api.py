"""Full request lifecycle through the HTTP app, with a fake backend."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from kura.api.pipeline import Gateway
from kura.backends.base import BackendError, BackendTimeoutError
from kura.backends.fake import FakeBackend
from kura.cache.memory import MemoryCache
from tests.helpers import chat_request
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def cache() -> MemoryCache:
    return MemoryCache(capacity=100)


@dataclass
class Api:
    client: httpx.AsyncClient
    gateway: Gateway

    async def post(self, body: dict[str, Any]) -> httpx.Response:
        """POST, then wait for the background cache write so the next call sees it."""
        response = await self.client.post(URL, json=body)
        await self.gateway.drain()
        return response


@pytest.fixture
async def api(backend: FakeBackend, cache: MemoryCache) -> AsyncIterator[Api]:
    app = make_app(backend, cache)
    async for client in client_for(app):
        yield Api(client, app.state.gateway)


async def test_healthz(api: Api) -> None:
    response = await api.client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_miss_then_exact_hit(
    api: Api, backend: FakeBackend, request_logs: LogCapture
) -> None:
    first = await api.post(chat_request())
    assert first.status_code == 200
    assert first.headers["x-kura-cache"] == "miss"
    assert request_logs.last["outcome"] == "miss"
    assert request_logs.last["billed"] is True

    second = await api.post(chat_request())
    assert second.status_code == 200
    assert second.headers["x-kura-cache"] == "exact_hit"
    assert backend.calls == 1
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["usage"] == first.json()["usage"]
    assert second.json()["id"] != first.json()["id"]
    assert second.json()["id"].startswith("kura-")
    log = request_logs.last
    assert log["outcome"] == "exact_hit"
    assert log["billed"] is False
    assert log["prompt_tokens"] == first.json()["usage"]["prompt_tokens"]


async def test_different_prompt_misses(api: Api, backend: FakeBackend) -> None:
    await api.post(chat_request("What is a mutex?"))
    response = await api.post(chat_request("What is a semaphore?"))
    assert response.headers["x-kura-cache"] == "miss"
    assert backend.calls == 2


async def test_namespace_change_misses(api: Api, backend: FakeBackend) -> None:
    await api.post(chat_request(max_tokens=10))
    response = await api.post(chat_request(max_tokens=11))
    assert response.headers["x-kura-cache"] == "miss"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (chat_request(temperature=None), "temperature_not_zero"),
        (chat_request(temperature=0.7), "temperature_not_zero"),
        (chat_request(model="unpinned-model"), "unpinned_model"),
        (chat_request(logit_bias={"1": 1}), "unrecognized_field"),
        (
            chat_request(
                messages=[
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"},
                ]
            ),
            "multi_turn",
        ),
    ],
)
async def test_bypass_is_never_cached(
    api: Api,
    backend: FakeBackend,
    cache: MemoryCache,
    request_logs: LogCapture,
    body: dict[str, Any],
    reason: str,
) -> None:
    body = {k: v for k, v in body.items() if v is not None}
    for _ in range(2):
        response = await api.post(body)
        assert response.status_code == 200
        assert response.headers["x-kura-cache"] == "bypass"
    assert backend.calls == 2
    assert len(cache) == 0
    assert request_logs.last["bypass_reason"] == reason
    assert request_logs.last["billed"] is True


async def test_cache_mode_none_bypasses(backend: FakeBackend, request_logs: LogCapture) -> None:
    async for client in client_for(make_app(backend, cache_mode="none")):
        for _ in range(2):
            response = await client.post(URL, json=chat_request())
            assert response.headers["x-kura-cache"] == "bypass"
    assert backend.calls == 2
    assert request_logs.last["bypass_reason"] == "cache_disabled"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"not json", "invalid request body"),
        (b'{"model": "m"}', "invalid request body"),
        (
            b'{"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": true}',
            "stream=true",
        ),
    ],
)
async def test_invalid_requests_are_rejected_without_calling_backend(
    api: Api,
    backend: FakeBackend,
    request_logs: LogCapture,
    content: bytes,
    message: str,
) -> None:
    response = await api.client.post(
        URL, content=content, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert message in error["message"]
    assert backend.calls == 0
    assert request_logs.last["outcome"] == "rejected"
    assert request_logs.last["status"] == 400


@pytest.mark.parametrize(
    ("error", "status", "error_type"),
    [
        (BackendError("bad input", status_code=400, retryable=False), 400, "upstream_error"),
        (BackendError("slow down", status_code=429, retryable=True), 429, "upstream_error"),
        (BackendError("down", status_code=503, retryable=True), 502, "upstream_error"),
        (BackendError("refused", status_code=None, retryable=True), 502, "upstream_error"),
        (BackendTimeoutError("slow"), 504, "upstream_timeout"),
    ],
)
async def test_backend_errors_map_to_openai_errors_and_are_not_cached(
    api: Api,
    backend: FakeBackend,
    cache: MemoryCache,
    request_logs: LogCapture,
    error: BackendError,
    status: int,
    error_type: str,
) -> None:
    backend.error = error
    response = await api.post(chat_request())
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert request_logs.last["status"] == status
    assert request_logs.last["error"]
    assert len(cache) == 0

    backend.error = None
    retry = await api.post(chat_request())
    assert retry.headers["x-kura-cache"] == "miss"
    assert backend.calls == 2


async def test_request_log_has_required_fields(api: Api, request_logs: LogCapture) -> None:
    await api.post(chat_request())
    log = request_logs.last
    for name in (
        "request_id",
        "outcome",
        "similarity",
        "stages_ms",
        "total_ms",
        "overhead_ms",
        "prompt_tokens",
        "completion_tokens",
        "namespace",
    ):
        assert name in log, name
    assert set(log["stages_ms"]) >= {"boundary", "exact_get", "backend"}
    assert log["overhead_ms"] == pytest.approx(
        log["total_ms"] - log["stages_ms"]["backend"], abs=0.01
    )


async def test_response_is_returned_before_cache_write_completes(backend: FakeBackend) -> None:
    class SlowPutCache(MemoryCache):
        async def put(self, *args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.03)
            await super().put(*args, **kwargs)

    cache = SlowPutCache(capacity=10)
    app = make_app(backend, cache)
    async for client in client_for(app):
        response = await client.post(URL, json=chat_request())
        assert response.status_code == 200
        assert app.state.gateway.pending_writes == 1
        await app.state.gateway.drain()
        assert len(cache) == 1
