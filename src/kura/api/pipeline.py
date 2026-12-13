"""The request lifecycle, independent of HTTP.

Week 1 lifecycle: boundary check -> exact lookup -> backend -> return, then a
background write to the exact cache. Coalescing and the semantic lookup slot
in between the exact lookup and the backend in week 2.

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


class Outcome(StrEnum):
    """How a request was served. Logged for every request."""

    BYPASS = "bypass"
    EXACT_HIT = "exact_hit"
    SEMANTIC_HIT = "semantic_hit"  # week 2
    COALESCED = "coalesced"  # week 2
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
    similarity: float | None = None
    status: int = 200
    error: str | None = None
    cache_errors: list[str] = field(default_factory=list)
    stages_ms: dict[str, float] = field(default_factory=dict)
    # Set by RequestLogMiddleware: from the request entering the app to the last
    # response byte handed to the server, so body parsing, validation and
    # response serialization all count as gateway time.
    total_ms: float | None = None
    overhead_ms: float | None = None  # total minus time inside the backend call
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    billed: bool = False  # True only if the backend was called for this request

    def finish(self, total_ms: float) -> None:
        """Record the end-to-end in-app time and derive overhead from it."""
        self.total_ms = round(total_ms, 3)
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
        ttl_s: float,
        cache_timeout_s: float,
        max_pending_writes: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend = backend
        self._exact = exact_cache
        self._ttl_s = ttl_s
        self._cache_timeout_s = cache_timeout_s
        self._max_pending_writes = max_pending_writes
        self._clock = clock
        self._pending: set[asyncio.Task[None]] = set()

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
        lookup = await self._guarded("exact_get", lambda: exact.get(key), log)
        if lookup is not None and lookup.entry is not None:
            log.outcome = Outcome.EXACT_HIT
            self._record_usage(lookup.entry.response, log)
            return GatewayResult(self._fresh_copy(lookup.entry.response), Outcome.EXACT_HIT)

        log.outcome = Outcome.MISS
        response = await self._call_backend(request, log)
        self._schedule_write(key, response, log)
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
        self, stage: str, op: Callable[[], Awaitable[T]], log: RequestLog | None
    ) -> T | None:
        """Run a cache operation under the time limit. Any failure returns None.

        Catches every Exception, not just CacheError: a bug inside a cache must
        not fail requests either. CancelledError is a BaseException and still
        propagates, so client disconnects and shutdown behave normally.
        """
        t = time.perf_counter()
        try:
            async with asyncio.timeout(self._cache_timeout_s):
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

    def _schedule_write(
        self, key: CacheKey, response: ChatCompletionResponse, log: RequestLog
    ) -> None:
        """Write to the cache after the response is returned, off the request's
        critical path. Bounded: if too many writes are in flight, drop this one."""
        if self._exact is None:
            return
        if len(self._pending) >= self._max_pending_writes:
            log.cache_errors.append("exact_put:queue_full")
            return
        now = self._clock()
        entry = CacheEntry(response, key.prompt, now, now + self._ttl_s)
        exact = self._exact
        task = asyncio.create_task(self._write(lambda: exact.put(key, entry)))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _write(self, op: Callable[[], Awaitable[None]]) -> None:
        await self._guarded("exact_put", op, log=None)

    async def drain(self) -> None:
        """Wait for in-flight cache writes (shutdown and tests)."""
        while self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)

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
