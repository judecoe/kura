"""Redis-specific behavior. What every cache must do is in the contract suite."""

import asyncio
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from kura.cache.base import MISS, CacheEntry, CacheError
from kura.cache.redis_exact import MAX_CONNECTIONS, RedisCache
from kura.schemas import ChatCompletionResponse
from tests.helpers import entry, key, redis_cache

pytestmark = pytest.mark.anyio

NOW = 1000.0


@pytest.fixture
async def cache(redis_url: str) -> AsyncIterator[RedisCache]:
    cache = redis_cache(redis_url, clock=lambda: NOW)
    yield cache
    await cache.aclose()


@pytest.fixture
async def raw(redis_url: str) -> AsyncIterator[Redis]:
    """A plain client, for looking at and tampering with what the cache stored."""
    client = Redis.from_url(redis_url)
    yield client
    await client.aclose()


async def test_exact_match_only(cache: RedisCache) -> None:
    await cache.put(key("What is a mutex?"), entry())
    for near in ("what is a mutex?", "What is a mutex? ", "What is a mutex"):
        assert await cache.get(key(near)) == MISS


async def test_put_overwrites(cache: RedisCache) -> None:
    await cache.put(key(), entry("first"))
    await cache.put(key(), entry("second"))
    assert (await cache.get(key())).entry == entry("second")


async def test_round_trip_keeps_unknown_fields_and_unicode(cache: RedisCache) -> None:
    body = entry("日本 🔒 \x00").response.model_dump(exclude_unset=True)
    body["system_fingerprint"] = "fp_1"
    body["choices"][0]["logprobs"] = None
    stored = CacheEntry(ChatCompletionResponse.model_validate(body), "蔵?", NOW, NOW + 0.1 + 0.2)
    await cache.put(key(), stored)
    assert (await cache.get(key())).entry == stored


async def test_redis_expires_the_key_itself(cache: RedisCache, raw: Redis) -> None:
    await cache.put(key(), entry(ttl_s=60.0))
    ttl_ms = await raw.pttl(cache._key(key()))
    assert 55_000 < ttl_ms <= 60_000


async def test_already_expired_entry_is_not_written(cache: RedisCache, raw: Redis) -> None:
    await cache.put(key(), entry(created_at=NOW - 60.0, ttl_s=60.0))
    assert await raw.exists(cache._key(key())) == 0


@pytest.mark.parametrize("value", ["not json", "[]", "{}", '{"response": {}}', b"\xff\xfe"])
async def test_unreadable_value_raises_then_put_repairs_it(
    cache: RedisCache, raw: Redis, value: str | bytes
) -> None:
    await raw.set(cache._key(key()), value, ex=60)
    with pytest.raises(CacheError, match="unreadable"):
        await cache.get(key())
    await cache.put(key(), entry())
    assert (await cache.get(key())).hit


async def test_wrong_redis_type_raises_cache_error(cache: RedisCache, raw: Redis) -> None:
    await raw.lpush(cache._key(key()), "x")
    await raw.expire(cache._key(key()), 60)
    with pytest.raises(CacheError, match="get failed"):
        await cache.get(key())


async def test_every_operation_raises_cache_error_when_redis_is_down(
    unused_tcp_port: int,
) -> None:
    down = RedisCache.from_url(f"redis://127.0.0.1:{unused_tcp_port}/0", timeout_s=0.05)
    with pytest.raises(CacheError, match="get failed"):
        await down.get(key())
    with pytest.raises(CacheError, match="put failed"):
        await down.put(key(), entry(created_at=4e9))
    with pytest.raises(CacheError, match="invalidate failed"):
        await down.invalidate(key())
    await down.aclose()


async def test_cancelled_get_never_leaks_its_reply_to_the_next_one(
    cache: RedisCache, raw: Redis
) -> None:
    """The pipeline cancels slow lookups. If the connection went back to the pool
    with that reply still on its way, the next request would read another
    prompt's answer."""
    other = key("What is a semaphore?")
    await cache.put(key(), entry("mutex answer"))
    await cache.put(other, entry("semaphore answer", prompt=other.prompt))

    await raw.client_pause(200)  # Redis holds replies back, then sends them
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await cache.get(key())
    await asyncio.sleep(0.25)

    lookup = await cache.get(other)
    assert lookup.entry is not None
    assert lookup.entry.response.choices[0].message.content == "semaphore answer"


async def connections_opened(raw: Redis) -> int:
    return int((await raw.info("stats"))["total_connections_received"])


async def test_timed_out_lookups_keep_their_connections(cache: RedisCache, raw: Redis) -> None:
    """Dropping a connection on every timeout meant opening another one, which slowed
    the event loop and caused more timeouts."""
    before = await connections_opened(raw)
    for _ in range(5):
        await raw.client_pause(60)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await asyncio.gather(*(cache.get(key()) for _ in range(MAX_CONNECTIONS)))
        await asyncio.sleep(0.1)
        assert await cache.get(key()) == MISS
    # Room for the container health check, which connects every second.
    assert await connections_opened(raw) - before <= MAX_CONNECTIONS + 10


async def test_a_stuck_redis_cannot_pile_up_commands(
    cache: RedisCache, raw: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kura.cache.redis_exact.MAX_COMMANDS", 5)
    await raw.client_pause(100)
    lookups = [asyncio.create_task(cache.get(key())) for _ in range(5)]
    await asyncio.sleep(0.01)
    for lookup in lookups:
        lookup.cancel()  # the callers give up, but the commands are still running
    await asyncio.gather(*lookups, return_exceptions=True)
    with pytest.raises(CacheError, match="busy"):
        await cache.get(key())
    await asyncio.sleep(0.4)  # Redis ends a pause up to 100 ms late
    assert await cache.get(key()) == MISS  # recovers once Redis answers


async def test_close_does_not_wait_for_a_stuck_command(redis_url: str, raw: Redis) -> None:
    cache = redis_cache(redis_url)
    await raw.client_pause(500)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await cache.get(key())
    async with asyncio.timeout(0.2):
        await cache.aclose()
    await raw.ping()  # wait out the pause, so the next test starts clean


async def test_more_callers_than_connections_wait_their_turn(cache: RedisCache) -> None:
    await cache.put(key(), entry())
    lookups = await asyncio.gather(*(cache.get(key()) for _ in range(200)))
    assert all(lookup.hit for lookup in lookups)


def test_bad_url_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="scheme"):
        RedisCache.from_url("http://127.0.0.1:6379", timeout_s=1.0)


async def test_compose_redis_has_bounded_memory(raw: Redis) -> None:
    """RedisCache relies on the server for its bound, so check the server has one."""
    config = await raw.config_get("maxmemory*")
    assert int(config["maxmemory"] or 0) > 0
    assert config["maxmemory-policy"] == "allkeys-lru"
