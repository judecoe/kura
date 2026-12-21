"""Fault injection: cache failures never fail a request."""

import asyncio

import pytest

from kura.api.pipeline import RequestLog
from kura.backends.fake import FakeBackend
from kura.cache.base import CacheEntry, CacheError, Lookup
from kura.cache.memory import MemoryCache
from kura.keys import CacheKey
from tests.helpers import chat_request, parsed_request
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"


class FaultyCache(MemoryCache):
    """A MemoryCache whose get/put can raise or hang on demand."""

    def __init__(self, *, get_fault: str | None = None, put_fault: str | None = None) -> None:
        super().__init__(capacity=10)
        self.get_fault = get_fault
        self.put_fault = put_fault

    @staticmethod
    async def _fault(kind: str | None) -> None:
        if kind == "error":
            raise CacheError("injected")
        if kind == "bug":
            raise RuntimeError("injected bug")
        if kind == "hang":
            await asyncio.sleep(3600)

    async def get(self, key: CacheKey) -> Lookup:
        await self._fault(self.get_fault)
        return await super().get(key)

    async def put(self, key: CacheKey, entry: CacheEntry) -> None:
        await self._fault(self.put_fault)
        await super().put(key, entry)


@pytest.mark.parametrize(
    ("fault", "error"), [("error", "CacheError"), ("bug", "RuntimeError"), ("hang", "TimeoutError")]
)
async def test_failed_lookup_falls_through_to_backend(
    fault: str, error: str, request_logs: LogCapture
) -> None:
    backend = FakeBackend()
    app = make_app(backend, FaultyCache(get_fault=fault), cache_timeout_s=0.02)
    async for client in client_for(app):
        response = await client.post(URL, json=chat_request())
    assert response.status_code == 200
    assert response.headers["x-kura-cache"] == "miss"
    assert backend.calls == 1
    log = request_logs.last
    assert log["cache_errors"] == [f"exact_get:{error}"]
    if fault == "hang":
        assert log["stages_ms"]["exact_get"] < 500  # the time limit cut it off


@pytest.mark.parametrize("fault", ["error", "bug", "hang"])
async def test_failed_write_does_not_affect_response(fault: str) -> None:
    backend = FakeBackend()
    cache = FaultyCache(put_fault=fault)
    app = make_app(backend, cache, cache_timeout_s=0.02)
    async for client in client_for(app):
        response = await client.post(URL, json=chat_request())
        await app.state.gateway.drain()
    assert response.status_code == 200
    assert len(cache) == 0


async def test_cache_recovers_after_fault_clears() -> None:
    backend = FakeBackend()
    cache = FaultyCache(get_fault="error")
    app = make_app(backend, cache)
    async for client in client_for(app):
        await client.post(URL, json=chat_request())
        await app.state.gateway.drain()
        cache.get_fault = None
        response = await client.post(URL, json=chat_request())
    assert response.headers["x-kura-cache"] == "exact_hit"


async def test_full_write_queue_drops_write_and_logs(request_logs: LogCapture) -> None:
    backend = FakeBackend()
    cache = FaultyCache(put_fault="hang")
    app = make_app(backend, cache, cache_timeout_s=0.2, max_pending_writes=1)
    async for client in client_for(app):
        first = await client.post(URL, json=chat_request("one"))
        second = await client.post(URL, json=chat_request("two"))
        assert app.state.gateway.pending_writes == 1
        await app.state.gateway.drain()
    assert first.status_code == second.status_code == 200
    assert request_logs.events[-2]["cache_errors"] == []
    assert request_logs.last["cache_errors"] == ["exact_put:queue_full"]


async def test_cancellation_is_not_swallowed() -> None:
    """Fail-open catches Exception, not BaseException: cancelling a request
    (client disconnect, shutdown) still cancels it."""
    backend = FakeBackend()
    app = make_app(backend, FaultyCache(get_fault="hang"), cache_timeout_s=10.0)
    gateway = app.state.gateway

    task = asyncio.create_task(gateway.handle(parsed_request(), RequestLog("r")))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert backend.calls == 0


async def test_drain_finishes_when_writes_are_done_but_not_yet_removed() -> None:
    """Shutdown calls drain. It used to spin forever if it ran between a write
    finishing and the callback that removes it. Without the fix, this test hangs."""
    gateway = make_app(FakeBackend()).state.gateway

    async def write() -> None:
        return None

    done = asyncio.create_task(write())
    await done
    gateway._pending.add(done)  # finished, and its callback hasn't run
    await gateway.drain()
    assert gateway.pending_writes == 0
