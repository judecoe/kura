"""Semantic-cache behavior. What every cache must do is in the contract suite."""

import asyncio
import threading
from collections.abc import Mapping

import pytest

from kura.cache.base import MISS, CacheError
from kura.cache.semantic import RECENT_VECTORS, SemanticCache
from kura.embedding import Vector
from tests.helpers import FakeEmbedder, entry, key, namespace, unit

pytestmark = pytest.mark.anyio

# cos(a, near) = 0.96, cos(a, far) = 0.6, cos(near, far) = 0.8
VECTORS: Mapping[str, Vector | None] = {
    "a": unit(1.0),
    "near": unit(0.96, 0.28),
    "far": unit(0.6, 0.8),
    "unreadable": None,
}


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(
    *, threshold: float = 0.9, capacity: int = 100, clock: Clock | None = None
) -> tuple[SemanticCache, FakeEmbedder]:
    embedder = FakeEmbedder(VECTORS)
    cache = SemanticCache(embedder, threshold=threshold, capacity=capacity, clock=clock or Clock())
    return cache, embedder


async def test_similar_prompt_hits_and_reports_its_score() -> None:
    cache, _ = make()
    await cache.put(key("a"), entry("answer", prompt="a"))
    lookup = await cache.get(key("near"))
    assert lookup.entry == entry("answer", prompt="a")
    assert lookup.score == pytest.approx(0.96)


async def test_below_threshold_misses_but_still_reports_the_score() -> None:
    cache, _ = make()
    await cache.put(key("a"), entry())
    lookup = await cache.get(key("far"))
    assert not lookup.hit
    assert lookup.score == pytest.approx(0.6)


async def test_threshold_decides() -> None:
    for threshold, hit in ((0.95, True), (0.97, False)):
        cache, _ = make(threshold=threshold)
        await cache.put(key("a"), entry())
        assert (await cache.get(key("near"))).hit is hit


async def test_nearest_entry_wins() -> None:
    cache, _ = make(threshold=0.75)  # both stored entries would qualify
    assert await cache.get(key("near")) == MISS  # empty index: no score either
    for prompt in ("far", "a"):
        await cache.put(key(prompt), entry(prompt, prompt=prompt))
    assert len(cache) == 2
    assert (await cache.get(key("near"))).entry == entry("a", prompt="a")


async def test_similar_prompt_in_another_namespace_misses() -> None:
    cache, _ = make()
    await cache.put(key("a", namespace(max_tokens=10)), entry())
    assert await cache.get(key("a", namespace(max_tokens=11))) == MISS


async def test_first_of_two_near_duplicates_wins() -> None:
    cache, _ = make()
    await cache.put(key("a"), entry("first", prompt="a"))
    await cache.put(key("near"), entry("second", prompt="near"))
    assert len(cache) == 1
    assert (await cache.get(key("near"))).entry == entry("first", prompt="a")


async def test_expired_near_duplicate_is_replaced() -> None:
    clock = Clock()
    cache, _ = make(clock=clock)
    await cache.put(key("a"), entry("old", prompt="a", ttl_s=60))
    clock.now += 60
    fresh = entry("new", prompt="near", created_at=clock.now)
    await cache.put(key("near"), fresh)
    assert (await cache.get(key("a"))).entry == fresh
    assert len(cache) == 1


async def test_expired_nearest_entry_does_not_hide_a_live_one() -> None:
    clock = Clock()
    cache, _ = make(threshold=0.7, clock=clock)
    await cache.put(key("far"), entry("live", prompt="far", ttl_s=1000))
    await cache.put(key("a"), entry("short", prompt="a", ttl_s=10))
    assert (await cache.get(key("near"))).entry == entry("short", prompt="a", ttl_s=10)
    clock.now += 10
    lookup = await cache.get(key("near"))
    assert lookup.entry == entry("live", prompt="far", ttl_s=1000)
    assert lookup.score == pytest.approx(0.8)
    assert len(cache) == 1


async def test_unreadable_prompt_never_hits_and_is_never_stored() -> None:
    cache, _ = make()
    await cache.put(key("unreadable"), entry())
    assert await cache.get(key("unreadable")) == MISS
    assert len(cache) == 0


async def test_full_index_skips_new_entries_until_some_expire() -> None:
    clock = Clock()
    cache, _ = make(capacity=2, clock=clock)
    other = namespace(max_tokens=1)
    await cache.put(key("a", other), entry(ttl_s=10))
    await cache.put(key("a"), entry(ttl_s=1000))
    await cache.put(key("far"), entry(ttl_s=1000))
    assert len(cache) == 2
    assert not (await cache.get(key("far"))).hit
    clock.now += 10  # frees the slot held by the other namespace
    await cache.put(key("far"), entry("in", prompt="far", created_at=clock.now))
    assert (await cache.get(key("far"))).hit
    assert len(cache) == 2


async def test_empty_namespaces_are_dropped() -> None:
    """Otherwise every new system prompt would leave an index behind forever."""
    cache, _ = make()
    for i in range(5):
        k = key("a", namespace(max_tokens=i))
        await cache.get(k)
        await cache.put(k, entry())
        await cache.invalidate(k)
    assert len(cache) == 0
    assert cache._stores == {}


async def test_write_reuses_the_vector_from_the_lookup() -> None:
    cache, embedder = make()
    await cache.get(key("a"))
    await cache.put(key("a"), entry())
    assert embedder.calls == ["a"]


async def test_remembered_vectors_are_bounded() -> None:
    cache, _ = make()
    for i in range(RECENT_VECTORS + 10):
        await cache.get(key(f"prompt {i}"))
    assert len(cache._recent) == RECENT_VECTORS


async def test_index_work_stays_on_one_thread_off_the_event_loop() -> None:
    clock_threads: set[int] = set()

    def clock() -> float:  # only index work reads the clock
        clock_threads.add(threading.get_ident())
        return 1000.0

    cache = SemanticCache(FakeEmbedder(), threshold=0.9, capacity=100, clock=clock)
    await asyncio.gather(*(cache.put(key(f"p{i}"), entry()) for i in range(20)))
    await asyncio.gather(*(cache.get(key(f"p{i}")) for i in range(20)))
    assert len(clock_threads) == 1
    assert threading.get_ident() not in clock_threads


async def test_concurrent_reads_writes_and_removals_stay_consistent() -> None:
    cache = SemanticCache(FakeEmbedder(), threshold=0.9, capacity=1000, clock=Clock())

    async def one(i: int) -> None:
        k = key(f"prompt {i}")
        await cache.put(k, entry(str(i), prompt=k.prompt))
        assert (await cache.get(k)).entry == entry(str(i), prompt=k.prompt)
        if i % 2:
            assert await cache.invalidate(k)
            assert not (await cache.get(k)).hit

    await asyncio.gather(*(one(i) for i in range(200)))
    assert len(cache) == 100
    for i in range(0, 200, 2):
        assert (await cache.get(key(f"prompt {i}"))).hit


class BrokenEmbedder(FakeEmbedder):
    async def embed(self, text: str) -> Vector | None:
        raise RuntimeError("model fell over")


async def test_embedding_failure_raises_cache_error() -> None:
    cache = SemanticCache(BrokenEmbedder(), threshold=0.9, capacity=10)
    with pytest.raises(CacheError, match="embed failed"):
        await cache.get(key())
    with pytest.raises(CacheError, match="embed failed"):
        await cache.put(key(), entry())


async def test_index_failure_raises_cache_error() -> None:
    cache, embedder = make()
    await cache.put(key("a"), entry())
    embedder.vectors["bad"] = unit(1.0)[:3]  # wrong dimension: FAISS refuses it
    with pytest.raises(CacheError, match="search failed"):
        await cache.get(key("bad"))
    assert (await cache.get(key("a"))).hit  # still usable afterwards


@pytest.mark.parametrize(("threshold", "capacity"), [(0.0, 1), (1.1, 1), (0.9, 0)])
def test_rejects_bad_settings(threshold: float, capacity: int) -> None:
    with pytest.raises(ValueError, match="must be"):
        SemanticCache(FakeEmbedder(), threshold=threshold, capacity=capacity)
