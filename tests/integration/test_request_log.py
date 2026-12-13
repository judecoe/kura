"""The request log line: one per chat request, timed end to end."""

from typing import Any

import httpx
import pytest

from kura.backends.base import BackendError
from kura.backends.fake import FakeBackend
from kura.cache.memory import MemoryCache
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse
from tests.helpers import chat_request
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"


@pytest.mark.parametrize(
    ("content", "error", "status"),
    [
        (chat_request(), None, 200),
        ({"model": "m"}, None, 400),
        (chat_request(), BackendError("down", status_code=503, retryable=True), 502),
    ],
)
async def test_exactly_one_line_per_request(
    request_logs: LogCapture, content: dict[str, Any], error: BackendError | None, status: int
) -> None:
    backend = FakeBackend(error=error)
    async for client in client_for(make_app(backend, MemoryCache(capacity=10))):
        response = await client.post(URL, json=content)
    assert response.status_code == status
    assert len(request_logs.events) == 1
    log = request_logs.last
    assert log["status"] == status
    assert log["request_id"] == response.headers["x-kura-request-id"]
    assert log["total_ms"] is not None


async def test_total_covers_the_whole_pipeline(request_logs: LogCapture) -> None:
    backend = FakeBackend(delay_s=0.01)
    async for client in client_for(make_app(backend, MemoryCache(capacity=10))):
        await client.post(URL, json=chat_request())
    log = request_logs.last
    stages = log["stages_ms"]
    assert log["total_ms"] >= stages["pipeline"] >= stages["backend"] >= 10
    assert log["overhead_ms"] == pytest.approx(log["total_ms"] - stages["backend"], abs=0.01)


async def test_other_paths_are_not_logged(request_logs: LogCapture) -> None:
    async for client in client_for(make_app(FakeBackend())):
        await client.get("/healthz")
    assert request_logs.events == []


class ExplodingBackend(FakeBackend):
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        raise RuntimeError("bug in backend")


async def test_unhandled_error_is_logged_as_500(request_logs: LogCapture) -> None:
    app = make_app(ExplodingBackend(), MemoryCache(capacity=10))
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://kura") as client:
        response = await client.post(URL, json=chat_request())
    assert response.status_code == 500
    assert len(request_logs.events) == 1
    assert request_logs.last["status"] == 500
    assert "RuntimeError" in request_logs.last["error"]
