"""The request lifecycle, independent of HTTP.

Boundary check -> exact lookup -> coalescing -> semantic lookup -> backend ->
return, then background writes to both caches.

Coalescing: while one request (the leader) is working out an answer, identical
requests wait for it instead of repeating the work. If the leader fails, each
waiter calls the backend itself.

Fail-open: every cache operation runs through `_guarded`, which applies a time
limit and turns any exception into "no result" plus a log entry. A cache fault
can make a request slower or uncached, never failed.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from kura.backends.base import Backend, BackendError
from kura.boundary import Bypass, BypassReason, Cacheable, classify
from kura.cache.base import Cache, CacheEntry
from kura.keys import CacheKey
from kura.obs import EVENT_ATTR
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse

request_logger = logging.getLogger("kura.request")
cache_logger = logging.getLogger("kura.cache")


type CacheWrite = tuple[str, Cache, float]  # stage, cache, time limit


class Outcome(StrEnum):
    """How a request was served. Logged for every request."""

    BYPASS = "bypass"
    EXACT_HIT = "exact_hit"
    SEMANTIC_HIT = "semantic_hit"
    COALESCED = "coalesced"  # shared the answer of an identical request in flight
    MISS = "miss"
    REJECTED = "rejected"  # invalid request; never reached the cache or backend


@dataclass
class RequestLog:
    """Fields of the one log line every request produces."""

    request_id: str
    model: str | None = None
    backend: str | None = None
    outcome: Outcome | None = None
    bypass_reason: BypassReason | None = None
    bypass_detail: str | None = None
    namespace: str | None = None  # first 12 hex chars of the namespace digest
    similarity: float | None = None  # best semantic score, logged on misses too
    # Coalesced requests only: how the shared answer was found. "semantic_hit" means
    # this request was served a semantic match too, so it counts in false-hit rates.
    leader_outcome: Outcome | None = None
    status: int = 200
    error: str | None = None
    cache_errors: list[str] = field(default_factory=list)
    stages_ms: dict[str, float] = field(default_factory=dict)
    # Set by RequestLogMiddleware: from the request entering the app to the last
    # response byte handed to the server, so body parsing, validation and
    # response serialization all count as gateway time.
    total_ms: float | None = None
    # Total minus time inside the backend call. None if the request waited for a
    # leader: that wait mixes the leader's gateway time with its backend time.
    overhead_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    billed: bool = False  # True only if the backend was called for this request

    def finish(self, total_ms: float) -> None:
        """Record the end-to-end in-app time and derive overhead from it."""
        self.total_ms = round(total_ms, 3)
        if "coalesce_wait" not in self.stages_ms:
            self.overhead_ms = round(total_ms - self.stages_ms.get("backend", 0.0), 3)

    def emit(self) -> None:
        level = logging.WARNING if self.status >= 500 else logging.INFO
        request_logger.log(level, "request", extra={EVENT_ATTR: asdict(self)})


@dataclass(frozen=True)
class GatewayResult:
    response: ChatCompletionResponse
    outcome: Outcome
    similarity: float | None = None


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class Gateway:
    """Serves chat completions through the caches, with fail-open semantics."""

    def __init__(
        self,
        *,
        backend: Backend,
        exact_cache: Cache | None,
        semantic_cache: Cache | None = None,
        ttl_s: float,
        cache_timeout_s: float,
        semantic_timeout_s: float = 0.100,
        max_pending_writes: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend = backend
        self._exact = exact_cache
        self._semantic = semantic_cache
        self._ttl_s = ttl_s
        self._cache_timeout_s = cache_timeout_s
        self._semantic_timeout_s = semantic_timeout_s
        self._max_pending_writes = max_pending_writes
        self._clock = clock
        self._pending: set[asyncio.Task[None]] = set()
        # Exact digest -> the answer its leader is working on, or None if the leader
        # failed. Holds at most one item per request in progress.
        self._flights: dict[str, asyncio.Future[GatewayResult | None]] = {}

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def pending_writes(self) -> int:
        return len(self._pending)

    async def handle(self, request: ChatCompletionRequest, log: RequestLog) -> GatewayResult:
        """Serve one request. Raises BackendError if the backend had to be called
        and failed. The caller times the whole request and emits `log`."""
        start = time.perf_counter()
        log.model = request.model
        log.backend = self._backend.name
        try:
            return await self._handle(request, log)
        finally:
            log.stages_ms["pipeline"] = _ms_since(start)

    async def _handle(self, request: ChatCompletionRequest, log: RequestLog) -> GatewayResult:
        t = time.perf_counter()
        decision = self._decide(request)
        log.stages_ms["boundary"] = _ms_since(t)
        if isinstance(decision, Bypass):
            return await self._serve_bypass(request, decision, log)
        exact = self._exact
        if exact is None:  # unreachable (_decide returns CACHE_DISABLED); narrows the type
            return await self._serve_bypass(request, Bypass(BypassReason.CACHE_DISABLED), log)
        return await self._serve_cacheable(request, decision.key, exact, log)

    def _decide(self, request: ChatCompletionRequest) -> Cacheable | Bypass:
        if self._exact is None:
            return Bypass(BypassReason.CACHE_DISABLED)
        identity = self._backend.model_identity(request.model)
        if identity is None:
            return Bypass(BypassReason.UNPINNED_MODEL, request.model)
        return classify(request, identity)

    async def _serve_bypass(
        self, request: ChatCompletionRequest, bypass: Bypass, log: RequestLog
    ) -> GatewayResult:
        log.bypass_reason, log.bypass_detail = bypass.reason, bypass.detail or None
        log.outcome = Outcome.BYPASS
        response = await self._call_backend(request, log)
        return GatewayResult(response, Outcome.BYPASS)

    async def _serve_cacheable(
        self, request: ChatCompletionRequest, key: CacheKey, exact: Cache, log: RequestLog
    ) -> GatewayResult:
        log.namespace = key.namespace.digest()[:12]
        lookup = await self._guarded(
            "exact_get", lambda: exact.get(key), self._cache_timeout_s, log
        )
        if lookup is not None and lookup.entry is not None:
            log.outcome = Outcome.EXACT_HIT
            self._record_usage(lookup.entry.response, log)
            return GatewayResult(self._fresh_copy(lookup.entry.response), Outcome.EXACT_HIT)

        digest = key.exact_digest()
        flight = self._flights.get(digest)
        if flight is not None:
            shared = await self._wait_for_leader(flight, log)
            if shared is not None:
                return shared
            # No semantic lookup: the leader already tried, and this request has
            # waited long enough.
            return await self._serve_miss(request, key, [self._exact_write(exact)], log)

        # No await since the check above, so two requests can't both become leader.
        flight = asyncio.get_running_loop().create_future()
        self._flights[digest] = flight
        try:
            result = await self._lead(request, key, exact, log)
            flight.set_result(result)
            return result
        finally:
            # Runs on failure and cancellation too, so waiters are never stranded.
            del self._flights[digest]
            if not flight.done():
                flight.set_result(None)

    async def _wait_for_leader(
        self, flight: asyncio.Future[GatewayResult | None], log: RequestLog
    ) -> GatewayResult | None:
        """The leader's answer, or None if the leader failed."""
        t = time.perf_counter()
        try:
            # shield: cancelling one waiter must not cancel the future they all share.
            result = await asyncio.shield(flight)
        finally:
            log.stages_ms["coalesce_wait"] = _ms_since(t)
        if result is None:
            return None
        log.outcome, log.leader_outcome = Outcome.COALESCED, result.outcome
        log.similarity = result.similarity
        self._record_usage(result.response, log)
        return GatewayResult(
            self._fresh_copy(result.response), Outcome.COALESCED, result.similarity
        )

    async def _lead(
        self, request: ChatCompletionRequest, key: CacheKey, exact: Cache, log: RequestLog
    ) -> GatewayResult:
        """Semantic lookup, then the backend."""
        semantic = self._semantic
        near = None
        if semantic is not None:
            near = await self._guarded(
                "semantic_get", lambda: semantic.get(key), self._semantic_timeout_s, log
            )
        if near is not None:
            log.similarity = near.score
            if near.entry is not None:
                # Not copied to the exact cache: that would turn one possibly wrong
                # match into an exact hit, which the similarity log can't show.
                log.outcome = Outcome.SEMANTIC_HIT
                self._record_usage(near.entry.response, log)
                response = self._fresh_copy(near.entry.response)
                return GatewayResult(response, Outcome.SEMANTIC_HIT, near.score)

        writes = [self._exact_write(exact)]
        # If the lookup just failed, a write would need the same broken or
        # overloaded embedder, so skip it.
        if semantic is not None and near is not None:
            writes.append(("semantic_put", semantic, self._semantic_timeout_s))
        return await self._serve_miss(request, key, writes, log)

    def _exact_write(self, exact: Cache) -> CacheWrite:
        return ("exact_put", exact, self._cache_timeout_s)

    async def _serve_miss(
        self,
        request: ChatCompletionRequest,
        key: CacheKey,
        writes: list[CacheWrite],
        log: RequestLog,
    ) -> GatewayResult:
        log.outcome = Outcome.MISS
        response = await self._call_backend(request, log)
        self._schedule_writes(writes, key, response, log)
        return GatewayResult(response, Outcome.MISS)

    async def _call_backend(
        self, request: ChatCompletionRequest, log: RequestLog
    ) -> ChatCompletionResponse:
        t = time.perf_counter()
        log.billed = True
        try:
            response = await self._backend.complete(request)
        except BackendError as exc:
            log.error = str(exc)
            raise
        finally:
            log.stages_ms["backend"] = _ms_since(t)
        self._record_usage(response, log)
        return response

    async def _guarded[T](
        self, stage: str, op: Callable[[], Awaitable[T]], timeout_s: float, log: RequestLog | None
    ) -> T | None:
        """Run a cache operation under the time limit. Any failure returns None.

        Catches every Exception, not just CacheError: a bug inside a cache must
        not fail requests either. CancelledError is a BaseException and still
        propagates, so client disconnects and shutdown behave normally.
        """
        t = time.perf_counter()
        try:
            async with asyncio.timeout(timeout_s):
                return await op()
        except Exception as exc:
            failure = f"{stage}:{type(exc).__name__}"
            if log is not None:
                log.cache_errors.append(failure)
            cache_logger.warning(
                "cache operation failed; falling through",
                extra={EVENT_ATTR: {"stage": stage, "error": repr(exc)}},
            )
            return None
        finally:
            if log is not None:
                log.stages_ms[stage] = _ms_since(t)

    def _schedule_writes(
        self,
        writes: list[CacheWrite],
        key: CacheKey,
        response: ChatCompletionResponse,
        log: RequestLog,
    ) -> None:
        """Write to the caches after the response is returned, off the request's
        critical path. Bounded: if too many writes are in flight, drop the rest."""
        now = self._clock()
        entry = CacheEntry(response, key.prompt, now, now + self._ttl_s)
        for stage, cache, timeout_s in writes:
            if len(self._pending) >= self._max_pending_writes:
                log.cache_errors.append(f"{stage}:queue_full")
                continue
            task = asyncio.create_task(self._write(stage, cache, timeout_s, key, entry))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)

    async def _write(
        self, stage: str, cache: Cache, timeout_s: float, key: CacheKey, entry: CacheEntry
    ) -> None:
        await self._guarded(stage, lambda: cache.put(key, entry), timeout_s, log=None)

    async def drain(self) -> None:
        """Wait for in-flight cache writes (shutdown and tests)."""
        while self._pending:
            writes = list(self._pending)
            await asyncio.gather(*writes, return_exceptions=True)
            # Don't leave this to the tasks' own callbacks. If every write is already
            # done, gather returns without giving those a chance to run, and this
            # loop would spin forever.
            self._pending.difference_update(writes)

    def _fresh_copy(self, response: ChatCompletionResponse) -> ChatCompletionResponse:
        """A cached answer with a new id and timestamp. The body is otherwise
        unchanged, including the original usage, so clients see a normal response."""
        return response.model_copy(
            update={"id": f"kura-{uuid.uuid4().hex}", "created": int(self._clock())}
        )

    @staticmethod
    def _record_usage(response: ChatCompletionResponse, log: RequestLog) -> None:
        if response.usage is not None:
            log.prompt_tokens = response.usage.prompt_tokens
            log.completion_tokens = response.usage.completion_tokens
