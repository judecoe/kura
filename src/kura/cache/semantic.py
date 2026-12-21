"""Semantic cache: answers a prompt with the stored answer to a similar one.

Each namespace has its own flat FAISS index, so a search can't see another
namespace's entries. One thread owns every index and does all searches, inserts
and removals. FAISS can't be read while it is being changed, and with a single
owner that can't happen, so no locks are needed. A search is far quicker than
an embedding, so this thread isn't the bottleneck.

Capacity is fixed and shared by all namespaces. A full cache makes room by
dropping expired entries first, then the least recently used ones. It frees 1% of
capacity at a time because every FAISS removal call shifts the vectors it keeps.
At 10,000 entries a call takes up to several ms whether it removes 1 entry or 100,
so one call per insert would take most of this thread's time under load
(bench/index.py).
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import faiss
import numpy as np

from kura.cache.base import MISS, CacheEntry, CacheError, Lookup
from kura.embedding import Embedder, Vector
from kura.keys import CacheKey
from kura.threads import MAX_BACKLOG, BoundedPool

logger = logging.getLogger("kura.cache")

RECENT_VECTORS = 1024
EVICT_FRACTION = 0.01  # of capacity, freed each time the cache fills up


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
        max_backlog: int = MAX_BACKLOG,
    ) -> None:
        """`capacity` counts entries across all namespaces. Takes ownership of
        `embedder` and closes it in aclose(). Past `max_backlog` index jobs
        waiting or running, new ones fail at once (see kura.threads)."""
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._embedder = embedder
        self._threshold = threshold
        self._capacity = capacity
        self._evict_batch = max(1, int(capacity * EVICT_FRACTION))
        self._clock = clock
        # Vectors from recent lookups, so the write after a miss doesn't embed the
        # same prompt again. Only touched on the event loop.
        self._recent: OrderedDict[str, Vector] = OrderedDict()
        # Everything below is only touched on the index thread.
        self._thread = BoundedPool(1, name="kura-index", max_backlog=max_backlog)
        self._stores: dict[str, _Store] = {}
        self._next_id = itertools.count()
        # Vector ID -> namespace, least recently used first. An entry is used when it
        # is stored or answers a lookup. Exact hits don't count: they never get this
        # far, and telling this thread about each one would slow the fastest path.
        self._recency: OrderedDict[int, str] = OrderedDict()

    def __len__(self) -> int:
        return len(self._recency)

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
        return await _as_cache_error(what, self._thread.run(work))

    # ---- index thread only ----

    def _search(self, key: CacheKey, vector: Vector) -> Lookup:
        nearest = self._nearest(key.namespace.digest(), vector)
        if nearest is None:
            return MISS
        vector_id, entry, score = nearest
        if score < self._threshold:
            return Lookup(None, score)
        self._recency.move_to_end(vector_id)
        return Lookup(entry, score)

    def _insert(self, key: CacheKey, vector: Vector, entry: CacheEntry) -> None:
        if entry.is_expired(self._clock()):
            return
        namespace, digest = key.namespace.digest(), key.exact_digest()
        nearest = self._nearest(namespace, vector)
        if nearest is not None and nearest[2] >= self._threshold:
            return  # a lookup would already hit this entry, so the first one wins
        self._remove(namespace, [digest])  # only present if just below the threshold
        if len(self) >= self._capacity:
            self._make_room()
        store = self._stores.get(namespace)
        if store is None:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(self._embedder.dim))
            store = self._stores[namespace] = _Store(index)
        vector_id = next(self._next_id)
        with self._reset_on_failure(namespace):
            store.index.add_with_ids(vector[np.newaxis], np.array([vector_id], dtype=np.int64))
        store.entries[vector_id] = entry
        store.ids[digest] = vector_id
        store.digests[vector_id] = digest
        self._recency[vector_id] = namespace

    def _invalidate(self, key: CacheKey) -> bool:
        return self._remove(key.namespace.digest(), [key.exact_digest()]) > 0

    def _make_room(self) -> None:
        """Free a full batch, so the next insert doesn't have to do this again."""
        for namespace in list(self._stores):
            self._drop_expired(namespace)
        excess = len(self) - (self._capacity - self._evict_batch)
        oldest: dict[str, list[str]] = {}
        for vector_id, namespace in itertools.islice(self._recency.items(), max(0, excess)):
            digest = self._stores[namespace].digests[vector_id]
            oldest.setdefault(namespace, []).append(digest)
        for namespace, digests in oldest.items():
            self._remove(namespace, digests)

    def _nearest(self, namespace: str, vector: Vector) -> tuple[int, CacheEntry, float] | None:
        """Vector ID, entry and score of the most similar unexpired entry."""
        while (store := self._stores.get(namespace)) is not None:
            scores, ids = store.index.search(vector[np.newaxis], 1)
            vector_id = int(ids[0, 0])
            entry = store.entries[vector_id]
            if not entry.is_expired(self._clock()):
                return vector_id, entry, float(scores[0, 0])
            # Drop everything expired in one pass, not one neighbor at a time.
            self._drop_expired(namespace)
        return None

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
        with self._reset_on_failure(namespace):
            store.index.remove_ids(faiss.IDSelectorBatch(np.array(ids, dtype=np.int64)))
        for vector_id in ids:
            del store.entries[vector_id], store.digests[vector_id], self._recency[vector_id]
        if not store.entries:
            # Keep only namespaces that hold something, so clients sending many
            # different system prompts can't grow this dict without bound.
            del self._stores[namespace]
        return len(ids)

    @contextmanager
    def _reset_on_failure(self, namespace: str) -> Iterator[None]:
        """If FAISS fails while changing an index, empty that namespace. The index
        may no longer match our records of it, and then every later search near the
        mismatch would fail, or an invalidated entry would still be served."""
        try:
            yield
        except Exception:
            for vector_id in self._stores.pop(namespace).entries:
                del self._recency[vector_id]
            logger.warning("semantic index change failed; namespace %s emptied", namespace[:12])
            raise


async def _as_cache_error[T](what: str, work: Awaitable[T]) -> T:
    try:
        return await work
    except Exception as exc:
        raise CacheError(f"semantic {what} failed: {exc!r}") from exc
