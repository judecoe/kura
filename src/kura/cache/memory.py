"""In-process exact-match cache: the reference implementation of Cache.

Used in tests and as the cache when Redis isn't configured. Bounded: when
full, the least recently used entry is evicted.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

from kura.cache.base import MISS, CacheEntry, Lookup
from kura.keys import CacheKey


class MemoryCache:
    """Exact-match cache in an LRU-ordered dict keyed by CacheKey.exact_digest()."""

    def __init__(self, *, capacity: int, clock: Callable[[], float] = time.time) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    async def get(self, key: CacheKey) -> Lookup:
        digest = key.exact_digest()
        entry = self._entries.get(digest)
        if entry is None:
            return MISS
        if entry.is_expired(self._clock()):
            del self._entries[digest]
            return MISS
        self._entries.move_to_end(digest)
        return Lookup(entry)

    async def put(self, key: CacheKey, entry: CacheEntry) -> None:
        digest = key.exact_digest()
        self._entries[digest] = entry
        self._entries.move_to_end(digest)
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)

    async def invalidate(self, key: CacheKey) -> bool:
        return self._entries.pop(key.exact_digest(), None) is not None
