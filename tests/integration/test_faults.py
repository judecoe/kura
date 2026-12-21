"""Fault injection in the real caches, through the full gateway.

test_fail_open.py checks the pipeline's policy with a fake cache. Here Redis, the
embedder and FAISS themselves break, and each test also checks recovery. The rule
under test: a broken cache may cost a hit or some time, never the request.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Literal
from urllib.parse import urlsplit

import httpx
import pytest
from fastapi import FastAPI

from kura.backends.base import BackendError
from kura.backends.fake import FakeBackend
from kura.cache.memory import MemoryCache
from kura.cache.semantic import SemanticCache
from kura.embedding import Vector
from tests.helpers import FakeEmbedder, chat_request, redis_cache, unit
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"
VECTORS = {"original": unit(1.0), "paraphrase": unit(0.96, 0.28), "unrelated": unit(0.0, 1.0)}


class RedisProxy:
    """A TCP proxy in front of the test Redis that can break mid-request, so other
    tests using the same Redis aren't affected."""

    def __init__(self, redis_url: str) -> None:
        target = urlsplit(redis_url)
        self._target = (target.hostname or "127.0.0.1", target.port or 6379)
        self.fault: Literal["hang", "drop", "truncate"] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return f"redis://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/0"

    async def stop(self) -> None:
        self._server.close()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        up_reader, up_writer = await asyncio.open_connection(*self._target)
        try:
            # One request, one reply at a time, which is how RedisCache uses it.
            while data := await reader.read(65536):
                if self.fault == "hang":
                    await asyncio.sleep(3600)
                if self.fault == "drop":
                    return
                up_writer.write(data)
                reply = await up_reader.read(65536)
                if self.fault == "truncate":
                    writer.write(b"$100\r\nonly part of it")
                    await writer.drain()
                    return
                writer.write(reply)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            up_writer.close()
            with contextlib.suppress(Exception):
                writer.close()
            self._tasks.discard(task)


@pytest.fixture
async def proxy(redis_url: str) -> AsyncIterator[tuple[RedisProxy, str]]:
    proxy = RedisProxy(redis_url)
    url = await proxy.start()
    yield proxy, url
    await proxy.stop()


class FaultyEmbedder(FakeEmbedder):
    fault: Literal["error", "hang"] | None = None

    async def embed(self, text: str) -> Vector | None:
        if self.fault == "error":
            raise RuntimeError("injected")
        if self.fault == "hang":
            await asyncio.sleep(3600)
        return await super().embed(text)


def semantic_app(
    backend: FakeBackend,
    embedder: FakeEmbedder,
    exact: MemoryCache | None = None,
    timeout_s: float = 0.05,
) -> tuple[FastAPI, SemanticCache]:
    cache = SemanticCache(embedder, threshold=0.9, capacity=100)
    app = make_app(
        backend,
        exact if exact is not None else MemoryCache(capacity=100),
        cache,
        cache_mode="semantic",
        semantic_threshold=0.9,
        semantic_timeout_s=timeout_s,
    )
    return app, cache


async def ask(app: FastAPI, client: httpx.AsyncClient, prompt: str) -> str:
    """Send one request, check it was answered correctly, and return its outcome."""
    response = await client.post(URL, json=chat_request(prompt))
    await app.state.gateway.drain()
    assert response.status_code == 200
    outcome = response.headers["x-kura-cache"]
    source = "original" if outcome == "semantic_hit" else prompt
    assert response.json()["choices"][0]["message"]["content"] == f"answer to: {source}"
    return outcome


@pytest.fixture
def cache_warnings() -> Iterator[LogCapture]:
    handler = LogCapture()
    logger = logging.getLogger("kura.cache")
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


@pytest.mark.parametrize("fault", ["hang", "drop", "truncate"])
async def test_redis_breaking_mid_request(
    fault: Literal["hang", "drop", "truncate"],
    proxy: tuple[RedisProxy, str],
    request_logs: LogCapture,
) -> None:
    redis, url = proxy
    backend = FakeBackend()
    cache = redis_cache(url, timeout_s=0.5)
    app = make_app(backend, cache, cache_timeout_s=0.5)
    async for client in client_for(app):
        assert await ask(app, client, "original") == "miss"
        assert await ask(app, client, "original") == "exact_hit"
        redis.fault = fault
        assert await ask(app, client, "original") == "miss"
        [failure] = request_logs.last["cache_errors"]
        assert failure.startswith("exact_get:")
        assert request_logs.last["stages_ms"]["exact_get"] < 2000
        redis.fault = None
        assert await ask(app, client, "original") == "exact_hit"
    await cache.aclose()
    assert backend.calls == 2


@pytest.mark.parametrize(("fault", "error"), [("error", "CacheError"), ("hang", "TimeoutError")])
async def test_embedder_breaking(
    fault: Literal["error", "hang"], error: str, request_logs: LogCapture
) -> None:
    embedder = FaultyEmbedder(VECTORS)
    app, cache = semantic_app(FakeBackend(), embedder)
    async for client in client_for(app):
        assert await ask(app, client, "original") == "miss"
        embedder.fault = fault
        assert await ask(app, client, "original") == "exact_hit"  # needs no embedding
        assert await ask(app, client, "unrelated") == "miss"
        assert request_logs.last["cache_errors"] == [f"semantic_get:{error}"]
        embedder.fault = None
        assert await ask(app, client, "paraphrase") == "semantic_hit"
    await cache.aclose()


@pytest.mark.parametrize(("fault", "error"), [("error", "CacheError"), ("hang", "TimeoutError")])
async def test_index_search_breaking(
    fault: str, error: str, index_faults: dict[str, str], request_logs: LogCapture
) -> None:
    app, cache = semantic_app(FakeBackend(), FakeEmbedder(VECTORS))
    async for client in client_for(app):
        assert await ask(app, client, "original") == "miss"
        index_faults["search"] = fault
        assert await ask(app, client, "unrelated") == "miss"
        assert request_logs.last["cache_errors"] == [f"semantic_get:{error}"]
        assert request_logs.last["stages_ms"]["semantic_get"] < 250  # cut off, not waited out
        index_faults.clear()
        await asyncio.sleep(0.35 if fault == "hang" else 0)  # the index thread is stuck until then
        assert await ask(app, client, "paraphrase") == "semantic_hit"
    await cache.aclose()


@pytest.mark.parametrize("fault", ["error", "partial"])
async def test_index_write_breaking(
    fault: str, index_faults: dict[str, str], cache_warnings: LogCapture
) -> None:
    app, cache = semantic_app(FakeBackend(), FakeEmbedder(VECTORS), MemoryCache(capacity=1))
    index_faults["add_with_ids"] = fault
    async for client in client_for(app):
        assert await ask(app, client, "original") == "miss"
        assert len(cache) == 0
        assert cache_warnings.last["stage"] == "semantic_put"
        index_faults.clear()
        assert await ask(app, client, "unrelated") == "miss"  # pushes "original" out of exact
        assert await ask(app, client, "original") == "miss"
        assert await ask(app, client, "paraphrase") == "semantic_hit"
    await cache.aclose()


async def test_eviction_breaking(index_faults: dict[str, str]) -> None:
    embedder = FakeEmbedder()
    cache = SemanticCache(embedder, threshold=0.9, capacity=2)
    backend = FakeBackend()
    app = make_app(backend, None, cache, cache_mode="semantic", semantic_threshold=0.9)
    async for client in client_for(app):
        for prompt in ("p1", "p2"):
            await ask(app, client, prompt)
        assert len(cache) == 2
        index_faults["remove_ids"] = "error"
        for prompt in ("p3", "p4", "p5", "p6"):
            assert await ask(app, client, prompt) == "miss"
            assert len(cache) <= 2
        index_faults.clear()
        assert await ask(app, client, "p7") == "miss"
    await cache.aclose()
    assert backend.calls == 7


async def test_everything_breaking_at_once(
    proxy: tuple[RedisProxy, str], request_logs: LogCapture
) -> None:
    """With no working cache at all, concurrent requests are all still answered."""
    redis, url = proxy
    redis.fault = "drop"
    embedder = FaultyEmbedder()
    embedder.fault = "error"
    backend = FakeBackend(delay_s=0.01)
    exact = redis_cache(url, timeout_s=0.5)
    semantic = SemanticCache(embedder, threshold=0.9, capacity=100)
    app = make_app(
        backend,
        exact,
        semantic,
        cache_mode="semantic",
        semantic_threshold=0.9,
        cache_timeout_s=0.5,
    )
    async for client in client_for(app):
        outcomes = await asyncio.gather(*(ask(app, client, f"p{i}") for i in range(30)))
        assert outcomes == ["miss"] * 30
        assert backend.calls == 30
        for event in request_logs.events:
            stages = [e.split(":")[0] for e in event["cache_errors"]]
            assert stages == ["exact_get", "semantic_get"]

        # A backend failure on top is still reported as what it is.
        backend.error = BackendError("model down", status_code=500, retryable=True)
        response = await client.post(URL, json=chat_request("p99"))
        assert response.status_code == 502

        backend.error, redis.fault, embedder.fault = None, None, None
        assert await ask(app, client, "p0") == "miss"
        assert await ask(app, client, "p0") == "exact_hit"
    await exact.aclose()
    await semantic.aclose()
