"""Exact-match cache in Redis.

Each entry is one JSON string under `kura:exact:<exact_digest>`. Memory is
bounded by the server (`maxmemory` with `allkeys-lru`, see compose.yaml), not
by this class: Redis already does LRU eviction, and doing it here too would
cost extra round trips.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from kura.cache.base import MISS, CacheEntry, CacheError, Lookup
from kura.keys import CacheKey
from kura.schemas import ChatCompletionResponse

KEY_PREFIX = "kura:exact:"
MAX_CONNECTIONS = 16
# Commands waiting or running, including ones whose caller has given up.
MAX_COMMANDS = 256
# How long a connection may take to connect or reply before it is dropped. Much longer
# than the pipeline's limit on a lookup, which ends the lookup but not the command.
CONNECTION_TIMEOUT_S = 1.0


class RedisCache:
    """Exact-match cache keyed by CacheKey.exact_digest(), shared across restarts.

    A caller that gives up (the pipeline's time limit) doesn't stop its command. The
    command finishes in the background and hands its connection back clean. Stopping it
    halfway would mean dropping the connection, since its reply is still on the way,
    and under load reopening those caused more timeouts than it cured.
    """

    def __init__(
        self,
        client: Redis,
        *,
        key_prefix: str = KEY_PREFIX,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._client = client
        self._prefix = key_prefix
        self._clock = clock
        self._commands: set[asyncio.Task[Any]] = set()

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        timeout_s: float,
        key_prefix: str = KEY_PREFIX,
        clock: Callable[[], float] = time.time,
    ) -> RedisCache:
        """Build a cache with its own connection pool. Does not connect, so the
        gateway starts even if Redis is down. `timeout_s` limits the wait for a
        free connection. Raises ValueError on a bad URL."""
        pool = BlockingConnectionPool.from_url(
            url,
            # At the limit, wait for a free connection instead of failing.
            max_connections=MAX_CONNECTIONS,
            timeout=timeout_s,
            socket_timeout=CONNECTION_TIMEOUT_S,
            socket_connect_timeout=CONNECTION_TIMEOUT_S,
            # A retry would spend the caller's time limit on a server that just
            # failed. Falling through to the backend is the policy instead.
            retry=Retry(NoBackoff(), 0),
            # Skip the optional handshake round trips (HELLO, CLIENT SETINFO).
            # With them, a burst of new connections can outlast the time limit.
            protocol=2,
            driver_info=None,
        )
        return cls(Redis.from_pool(pool), key_prefix=key_prefix, clock=clock)

    async def get(self, key: CacheKey) -> Lookup:
        try:
            raw = await self._run(lambda: self._client.get(self._key(key)))
        except (RedisError, OSError) as exc:
            raise CacheError(f"redis get failed: {exc!r}") from exc
        if raw is None:
            return MISS
        entry = _decode(raw)
        # Redis deletes expired keys itself. This check covers the gap between
        # the two clocks, so expires_at is always what decides.
        return MISS if entry.is_expired(self._clock()) else Lookup(entry)

    async def put(self, key: CacheKey, entry: CacheEntry) -> None:
        # Relative TTL, so it doesn't matter if the Redis server's clock differs.
        ttl_ms = math.ceil((entry.expires_at - self._clock()) * 1000)
        if ttl_ms <= 0:
            return
        try:
            await self._run(lambda: self._client.set(self._key(key), _encode(entry), px=ttl_ms))
        except (RedisError, OSError) as exc:
            raise CacheError(f"redis put failed: {exc!r}") from exc

    async def invalidate(self, key: CacheKey) -> bool:
        try:
            removed = await self._run(lambda: self._client.delete(self._key(key)))
        except (RedisError, OSError) as exc:
            raise CacheError(f"redis invalidate failed: {exc!r}") from exc
        return bool(removed)

    async def aclose(self) -> None:
        """Stop commands still running and close every pooled connection."""
        commands = list(self._commands)
        for command in commands:
            command.cancel()
        await asyncio.gather(*commands, return_exceptions=True)
        await self._client.aclose()

    async def _run[T](self, command: Callable[[], Awaitable[T]]) -> T:
        """Run `command`, but leave it running if the caller is cancelled. Raises
        CacheError at once if too many are running already."""
        if len(self._commands) >= MAX_COMMANDS:
            raise CacheError(f"redis busy: {len(self._commands)} commands waiting or running")

        async def run() -> T:
            return await command()

        task = asyncio.create_task(run())
        self._commands.add(task)
        task.add_done_callback(self._finished)
        return await asyncio.shield(task)

    def _finished(self, task: asyncio.Task[Any]) -> None:
        self._commands.discard(task)
        if not task.cancelled():
            # Mark any error as seen. If the caller gave up, the pipeline has already
            # logged the timeout, and asyncio would log this one as never retrieved.
            task.exception()

    def _key(self, key: CacheKey) -> str:
        return self._prefix + key.exact_digest()


def _encode(entry: CacheEntry) -> str:
    return json.dumps(
        {
            # exclude_unset keeps exactly what the backend sent, unknown fields included.
            "response": entry.response.model_dump(mode="json", exclude_unset=True),
            "prompt": entry.prompt,
            "created_at": entry.created_at,
            "expires_at": entry.expires_at,
        }
    )


def _decode(raw: bytes | str) -> CacheEntry:
    """Parse a stored value. A value this version can't read is an error, not a
    miss, so it shows up in the logs; the next put overwrites it."""
    try:
        data: dict[str, Any] = json.loads(raw)
        return CacheEntry(
            response=ChatCompletionResponse.model_validate(data["response"]),
            prompt=str(data["prompt"]),
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise CacheError(f"unreadable redis entry: {type(exc).__name__}") from exc
