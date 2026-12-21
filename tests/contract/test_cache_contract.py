"""Behaviour every Cache implementation must have.

Behaviour that legitimately differs (overwrite vs first-wins, near-neighbour
hits) is tested per implementation, not here.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import pytest

from kura.cache.base import Cache
from kura.cache.memory import MemoryCache
from kura.cache.semantic import SemanticCache
from tests.helpers import FakeEmbedder, entry, key, namespace, redis_cache


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def _noop() -> None:
    return None


@dataclass
class Harness:
    cache: Cache
    clock: FakeClock
    settle: Callable[[], Awaitable[None]] = _noop  # wait until queued writes are visible
    close: Callable[[], Awaitable[None]] = _noop


def memory(clock: FakeClock, _redis_url: str) -> Harness:
    return Harness(MemoryCache(capacity=100, clock=clock), clock)


def redis(clock: FakeClock, redis_url: str) -> Harness:
    cache = redis_cache(redis_url, clock=clock)
    return Harness(cache, clock, close=cache.aclose)


def semantic(clock: FakeClock, _redis_url: str) -> Harness:
    cache = SemanticCache(FakeEmbedder(), threshold=0.9, capacity=100, clock=clock)
    return Harness(cache, clock, close=cache.aclose)


IMPLEMENTATIONS = [
    pytest.param(memory, id="memory"),
    pytest.param(redis, id="redis"),
    pytest.param(semantic, id="semantic"),
]

pytestmark = pytest.mark.anyio


@pytest.fixture(params=IMPLEMENTATIONS)
async def h(request: pytest.FixtureRequest, redis_url: str) -> AsyncIterator[Harness]:
    factory: Callable[[FakeClock, str], Harness] = request.param
    harness = factory(FakeClock(), redis_url)
    yield harness
    await harness.close()


async def test_empty_cache_misses(h: Harness) -> None:
    lookup = await h.cache.get(key())
    assert not lookup.hit
    assert lookup.entry is None


async def test_put_then_get_returns_entry(h: Harness) -> None:
    e = entry()
    await h.cache.put(key(), e)
    await h.settle()
    lookup = await h.cache.get(key())
    assert lookup.entry == e


async def test_never_crosses_namespaces(h: Harness) -> None:
    await h.cache.put(key(ns=namespace(max_tokens=10)), entry())
    await h.settle()
    assert not (await h.cache.get(key(ns=namespace(max_tokens=11)))).hit
    assert not (await h.cache.get(key(ns=namespace(model="other:model@1", max_tokens=10)))).hit


async def test_never_returns_expired_entries(h: Harness) -> None:
    await h.cache.put(key(), entry(created_at=1000.0, ttl_s=60.0))
    await h.settle()
    h.clock.now = 1059.9
    assert (await h.cache.get(key())).hit
    h.clock.now = 1060.0
    assert not (await h.cache.get(key())).hit


async def test_invalidate_removes_and_reports(h: Harness) -> None:
    await h.cache.put(key(), entry())
    await h.settle()
    assert await h.cache.invalidate(key()) is True
    assert not (await h.cache.get(key())).hit
    assert await h.cache.invalidate(key()) is False


async def test_invalidate_only_touches_its_own_key(h: Harness) -> None:
    other = key("What is a semaphore?")
    await h.cache.put(key(), entry())
    await h.cache.put(other, entry("A counter.", prompt=other.prompt))
    await h.settle()
    await h.cache.invalidate(key())
    assert (await h.cache.get(other)).hit
