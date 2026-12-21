"""The full request lifecycle with the semantic cache on."""

import asyncio

import pytest
from pydantic import ValidationError

from kura.api.app import create_app
from kura.backends.fake import FakeBackend
from kura.cache.memory import MemoryCache
from kura.cache.semantic import SemanticCache
from kura.config import Settings
from kura.embedding import Vector
from tests.helpers import FakeEmbedder, chat_request, unit
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"
VECTORS = {"original": unit(1.0), "paraphrase": unit(0.96, 0.28), "unrelated": unit(0.0, 1.0)}


def semantic(embedder: FakeEmbedder | None = None) -> SemanticCache:
    return SemanticCache(embedder or FakeEmbedder(VECTORS), threshold=0.9, capacity=100)


async def test_paraphrase_is_a_semantic_hit(request_logs: LogCapture) -> None:
    backend, exact = FakeBackend(), MemoryCache(capacity=10)
    app = make_app(backend, exact, semantic(), cache_mode="semantic", semantic_threshold=0.9)
    async for client in client_for(app):
        first = await client.post(URL, json=chat_request("original"))
        await app.state.gateway.drain()
        hit = await client.post(URL, json=chat_request("paraphrase"))
        repeat = await client.post(URL, json=chat_request("original"))
        miss = await client.post(URL, json=chat_request("unrelated"))

    assert first.headers["x-kura-cache"] == "miss"
    assert hit.headers["x-kura-cache"] == "semantic_hit"
    assert hit.headers["x-kura-similarity"] == "0.9600"
    assert hit.json()["choices"] == first.json()["choices"]
    assert hit.json()["id"] != first.json()["id"]
    assert repeat.headers["x-kura-cache"] == "exact_hit"
    assert miss.headers["x-kura-cache"] == "miss"
    assert "x-kura-similarity" not in miss.headers
    assert backend.calls == 2

    first_log, hit_log, repeat_log, miss_log = request_logs.events
    assert first_log["similarity"] is None  # nothing stored yet
    assert hit_log["similarity"] == pytest.approx(0.96)
    assert hit_log["billed"] is False
    assert hit_log["prompt_tokens"] is not None
    assert "semantic_get" not in repeat_log["stages_ms"]  # exact hits skip the embedding
    assert miss_log["similarity"] == pytest.approx(0.0, abs=1e-6)  # logged on misses too
    assert miss_log["billed"] is True


async def test_semantic_hit_is_not_copied_to_the_exact_cache() -> None:
    exact = MemoryCache(capacity=10)
    app = make_app(FakeBackend(), exact, semantic(), cache_mode="semantic", semantic_threshold=0.9)
    outcomes = []
    async for client in client_for(app):
        for prompt in ("original", "paraphrase", "paraphrase"):
            response = await client.post(URL, json=chat_request(prompt))
            outcomes.append(response.headers["x-kura-cache"])
            await app.state.gateway.drain()
    assert outcomes == ["miss", "semantic_hit", "semantic_hit"]
    assert len(exact) == 1


async def test_bypassed_requests_never_reach_the_semantic_cache() -> None:
    embedder = FakeEmbedder(VECTORS)
    app = make_app(
        FakeBackend(), None, semantic(embedder), cache_mode="semantic", semantic_threshold=0.9
    )
    async for client in client_for(app):
        await client.post(URL, json=chat_request("original", temperature=0.7))
        await app.state.gateway.drain()
    assert embedder.calls == []


class SlowEmbedder(FakeEmbedder):
    async def embed(self, text: str) -> Vector | None:
        self.calls.append(text)
        await asyncio.sleep(3600)
        return None


async def test_slow_embedding_is_cut_off_and_the_write_is_skipped(
    request_logs: LogCapture,
) -> None:
    embedder, exact = SlowEmbedder(), MemoryCache(capacity=10)
    app = make_app(
        FakeBackend(),
        exact,
        semantic(embedder),
        cache_mode="semantic",
        semantic_threshold=0.9,
        semantic_timeout_s=0.02,
    )
    async for client in client_for(app):
        response = await client.post(URL, json=chat_request("original"))
        await app.state.gateway.drain()
    assert response.status_code == 200
    assert response.headers["x-kura-cache"] == "miss"
    assert request_logs.last["cache_errors"] == ["semantic_get:TimeoutError"]
    assert len(embedder.calls) == 1  # the write didn't try to embed again
    assert len(exact) == 1  # and the exact cache was still written


def test_semantic_mode_requires_a_threshold() -> None:
    with pytest.raises(ValidationError, match="KURA_SEMANTIC_THRESHOLD"):
        Settings(cache_mode="semantic")


async def test_real_model_end_to_end() -> None:
    """Settings alone build the whole thing, and a real paraphrase hits."""
    # The default model scores this paraphrase 0.83 and the unrelated prompt far lower.
    settings = Settings(backend="fake", cache_mode="semantic", semantic_threshold=0.8)
    app = create_app(settings, backend=FakeBackend())
    outcomes = []
    async with app.router.lifespan_context(app):
        async for client in client_for(app):
            for prompt in (
                "How do I reset my password?",
                "What are the steps to change a forgotten password?",
                "How do I bake bread?",
            ):
                response = await client.post(URL, json=chat_request(prompt))
                outcomes.append(response.headers["x-kura-cache"])
                await app.state.gateway.drain()
    assert outcomes == ["miss", "semantic_hit", "miss"]
