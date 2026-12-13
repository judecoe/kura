import pytest

from kura.cache.base import MISS, CacheEntry, Lookup
from kura.cache.memory import MemoryCache
from tests.helpers import entry, key, response

pytestmark = pytest.mark.anyio


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError, match="capacity"):
        MemoryCache(capacity=0)


async def test_exact_match_only() -> None:
    cache = MemoryCache(capacity=10, clock=lambda: 1000.0)
    await cache.put(key("What is a mutex?"), entry())
    for near in ("what is a mutex?", "What is a mutex? ", "What is a mutex"):
        assert await cache.get(key(near)) == MISS


async def test_put_overwrites() -> None:
    cache = MemoryCache(capacity=10, clock=lambda: 1000.0)
    await cache.put(key(), entry("first"))
    await cache.put(key(), entry("second"))
    lookup = await cache.get(key())
    assert lookup.entry is not None
    assert lookup.entry.response.choices[0].message.content == "second"
    assert len(cache) == 1


async def test_evicts_least_recently_used_when_full() -> None:
    cache = MemoryCache(capacity=2, clock=lambda: 1000.0)
    a, b, c = key("a"), key("b"), key("c")
    await cache.put(a, entry())
    await cache.put(b, entry())
    assert (await cache.get(a)).hit  # a is now most recently used
    await cache.put(c, entry())
    assert len(cache) == 2
    assert not (await cache.get(b)).hit
    assert (await cache.get(a)).hit
    assert (await cache.get(c)).hit


async def test_expired_entry_is_removed_on_read() -> None:
    now = [1000.0]
    cache = MemoryCache(capacity=10, clock=lambda: now[0])
    await cache.put(key(), entry(ttl_s=1.0))
    now[0] = 1001.0
    assert not (await cache.get(key())).hit
    assert len(cache) == 0


async def test_exact_lookup_has_no_score() -> None:
    cache = MemoryCache(capacity=10, clock=lambda: 1000.0)
    await cache.put(key(), entry())
    assert (await cache.get(key())).score is None


def test_entry_requires_positive_ttl() -> None:
    with pytest.raises(ValueError, match="expires_at"):
        CacheEntry(response(), "p", 1000.0, 1000.0)


def test_lookup_hit_property() -> None:
    assert not MISS.hit
    assert Lookup(entry()).hit
