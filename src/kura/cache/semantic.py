"""Semantic cache: answers a prompt with the stored answer to a similar one.

Each namespace has its own flat FAISS index, so a search can't see another
namespace's entries. One thread owns every index and does all searches, inserts
and removals. FAISS can't be read while it is being changed, and with a single
owner that can't happen, so no locks are needed. A search is far quicker than
an embedding, so this thread isn't the bottleneck.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import faiss
import numpy as np

from kura.cache.base import MISS, CacheEntry, CacheError, Lookup
from kura.embedding import Embedder, Vector
from kura.keys import CacheKey

logger = logging.getLogger("kura.cache")

RECENT_VECTORS = 1024


@dataclass
class _Store:
    """One namespace: the vectors, and the entry behind each vector ID."""

    index: faiss.IndexIDMap
    entries: dict[int, CacheEntry] = field(default_factory=dict)
    ids: dict[str, int] = field(default_factory=dict)  # exact digest -> vector ID
    digests: dict[int, str] = field(default_factory=dict)  # the reverse


class SemanticCache:
    """Nearest-neighbor cache with a similarity threshold and a fixed capacity."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float,
        capacity: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """`capacity` counts entries across all namespaces. Takes ownership of
        `embedder` and closes it in aclose()."""
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._embedder = embedder
        self._threshold = threshold
        self._capacity = capacity
        self._clock = clock
        # Vectors from recent lookups, so the write after a miss doesn't embed the
        # same prompt again. Only touched on the event loop.
        self._recent: OrderedDict[str, Vector] = OrderedDict()
        # Everything below is only touched on the index thread.
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="kura-index")
        self._stores: dict[str, _Store] = {}
        self._next_id = itertools.count()
        self._size = 0
        self._warned_full = False

    def __len__(self) -> int:
        return self._size

    async def get(self, key: CacheKey) -> Lookup:
        vector = await _as_cache_error("embed", self._embedder.embed(key.prompt))
        if vector is None:
            return MISS
        self._remember(key.prompt, vector)
        return await self._on_index_thread("search", lambda: self._search(key, vector))

    async def put(self, key: CacheKey, entry: CacheEntry) -> None:
        vector = self._recent.get(key.prompt)
        if vector is None:
            vector = await _as_cache_error("embed", self._embedder.embed(key.prompt))
        if vector is None:
            return
        await self._on_index_thread("insert", lambda: self._insert(key, vector, entry))

    async def invalidate(self, key: CacheKey) -> bool:
        return await self._on_index_thread("invalidate", lambda: self._invalidate(key))

    async def aclose(self) -> None:
        self._thread.shutdown()
        await self._embedder.aclose()

    def _remember(self, prompt: str, vector: Vector) -> None:
        self._recent[prompt] = vector
        self._recent.move_to_end(prompt)
        if len(self._recent) > RECENT_VECTORS:
            self._recent.popitem(last=False)

    async def _on_index_thread[T](self, what: str, work: Callable[[], T]) -> T:
        future = asyncio.get_running_loop().run_in_executor(self._thread, work)
        return await _as_cache_error(what, future)

    # ---- index thread only ----

    def _search(self, key: CacheKey, vector: Vector) -> Lookup:
        entry, score = self._nearest(key.namespace.digest(), vector)
        if entry is None or score is None:
            return MISS
        return Lookup(entry if score >= self._threshold else None, score)

    def _insert(self, key: CacheKey, vector: Vector, entry: CacheEntry) -> None:
        if entry.is_expired(self._clock()):
            return
        namespace, digest = key.namespace.digest(), key.exact_digest()
        nearest, score = self._nearest(namespace, vector)
        if nearest is not None and score is not None and score >= self._threshold:
            return  # a lookup would already hit this entry, so the first one wins
        if self._size >= self._capacity:
            for other in list(self._stores):
                self._drop_expired(other)
        if self._size >= self._capacity:
            if not self._warned_full:
                self._warned_full = True
                logger.warning("semantic index is full; new entries are skipped")
            return
        self._remove(namespace, [digest])  # only present if just below the threshold
        store = self._stores.get(namespace)
        if store is None:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(self._embedder.dim))
            store = self._stores[namespace] = _Store(index)
        vector_id = next(self._next_id)
        store.index.add_with_ids(vector[np.newaxis], np.array([vector_id], dtype=np.int64))
        store.entries[vector_id] = entry
        store.ids[digest] = vector_id
        store.digests[vector_id] = digest
        self._size += 1

    def _invalidate(self, key: CacheKey) -> bool:
        return self._remove(key.namespace.digest(), [key.exact_digest()]) > 0

    def _nearest(self, namespace: str, vector: Vector) -> tuple[CacheEntry | None, float | None]:
        """The most similar unexpired entry and its score."""
        while (store := self._stores.get(namespace)) is not None:
            scores, ids = store.index.search(vector[np.newaxis], 1)
            entry = store.entries[int(ids[0, 0])]
            if not entry.is_expired(self._clock()):
                return entry, float(scores[0, 0])
            # Drop everything expired in one pass, not one neighbor at a time.
            self._drop_expired(namespace)
        return None, None

    def _drop_expired(self, namespace: str) -> None:
        now, store = self._clock(), self._stores[namespace]
        self._remove(
            namespace, [store.digests[i] for i, e in store.entries.items() if e.is_expired(now)]
        )

    def _remove(self, namespace: str, digests: list[str]) -> int:
        """Remove entries by exact digest; returns how many existed."""
        store = self._stores.get(namespace)
        if store is None:
            return 0
        ids = [store.ids.pop(d) for d in digests if d in store.ids]
        if not ids:
            return 0
        store.index.remove_ids(faiss.IDSelectorBatch(np.array(ids, dtype=np.int64)))
        for vector_id in ids:
            del store.entries[vector_id], store.digests[vector_id]
        self._size -= len(ids)
        if not store.entries:
            # Keep only namespaces that hold something, so clients sending many
            # different system prompts can't grow this dict without bound.
            del self._stores[namespace]
        return len(ids)


async def _as_cache_error[T](what: str, work: Awaitable[T]) -> T:
    try:
        return await work
    except Exception as exc:
        raise CacheError(f"semantic {what} failed: {exc!r}") from exc
