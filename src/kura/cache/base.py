"""The cache interface shared by the exact-match and semantic caches.

Caches raise CacheError on failure and never swallow it. Fail-open lives in
one place, the pipeline's guarded call, so the fault-injection tests have a
single place to aim at and no cache can quietly disagree about the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kura.keys import CacheKey
from kura.schemas import ChatCompletionResponse


class CacheError(Exception):
    """Any cache-side failure. The pipeline catches it and falls through to the backend."""


@dataclass(frozen=True)
class CacheEntry:
    """A stored backend answer.

    expires_at is set once by the pipeline (created_at + configured TTL), so an
    answer written to both caches expires at the same moment in both.
    """

    response: ChatCompletionResponse
    prompt: str  # the prompt that produced the answer, for audit and false-hit analysis
    created_at: float  # unix seconds
    expires_at: float  # unix seconds

    def __post_init__(self) -> None:
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be after created_at")

    def is_expired(self, now: float) -> bool:
        """True from expires_at onwards."""
        return now >= self.expires_at


@dataclass(frozen=True)
class Lookup:
    """Result of a cache get. entry None means a miss."""

    entry: CacheEntry | None
    score: float | None = None  # semantic: best similarity, reported on misses too; exact: None

    @property
    def hit(self) -> bool:
        return self.entry is not None


MISS = Lookup(entry=None)


class Cache(Protocol):
    """get / put / invalidate over CacheKey. Implementations: MemoryCache
    (reference and tests), Redis exact cache and FAISS semantic cache (week 2)."""

    async def get(self, key: CacheKey) -> Lookup:
        """Look up key. Never returns an expired entry. The semantic cache applies
        its threshold itself but still reports the best score. Raises CacheError."""
        ...

    async def put(self, key: CacheKey, entry: CacheEntry) -> None:
        """Store an entry. Exact: overwrite. Semantic: hand off to the single
        writer, which skips the insert if a near-duplicate exists (first entry
        wins), so the write may become visible after put returns. Raises CacheError."""
        ...

    async def invalidate(self, key: CacheKey) -> bool:
        """Remove the entry stored under exactly this key, not its semantic
        neighbours. Returns whether anything was removed. Raises CacheError."""
        ...
