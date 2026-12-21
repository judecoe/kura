"""FastAPI app: OpenAI-compatible POST /v1/chat/completions.

Run: uv run uvicorn kura.api.app:create_app --factory
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from kura.api.middleware import RequestLogMiddleware, request_log
from kura.api.pipeline import Gateway, Outcome, RequestLog
from kura.backends.base import Backend, BackendError, BackendTimeoutError
from kura.backends.fake import FakeBackend
from kura.backends.openai_compat import OpenAICompatibleBackend
from kura.cache.base import Cache
from kura.cache.memory import MemoryCache
from kura.cache.redis_exact import RedisCache
from kura.cache.semantic import SemanticCache
from kura.config import Settings
from kura.embedding import OnnxEmbedder
from kura.obs import configure_logging
from kura.schemas import ChatCompletionRequest, ErrorDetail, ErrorResponse

CHAT_PATH = "/v1/chat/completions"
CACHE_HEADER = "x-kura-cache"
SIMILARITY_HEADER = "x-kura-similarity"
REQUEST_ID_HEADER = "x-kura-request-id"


def build_backend(settings: Settings) -> Backend:
    """Construct the single active backend named in settings."""
    if settings.backend == "fake":
        return FakeBackend(models=settings.models or None, delay_s=settings.fake_delay_s)
    return OpenAICompatibleBackend(
        name="local",
        base_url=settings.local_base_url,
        models=settings.models,
        timeout_s=settings.backend_timeout_s,
    )


def build_semantic_cache(settings: Settings) -> SemanticCache:
    """Load the embedding model and build an empty semantic cache."""
    assert settings.semantic_threshold is not None  # noqa: S101 - Settings validated it
    embedder = OnnxEmbedder(
        settings.embed_model,
        workers=settings.embed_workers,
        threads_per_call=settings.embed_threads,
    )
    return SemanticCache(
        embedder, threshold=settings.semantic_threshold, capacity=settings.semantic_capacity
    )


def create_app(
    settings: Settings | None = None,
    *,
    backend: Backend | None = None,
    exact_cache: Cache | None = None,
    semantic_cache: Cache | None = None,
) -> FastAPI:
    """Build the app. `backend`, `exact_cache` and `semantic_cache` override what
    settings would construct (tests inject fakes). A cache that cache_mode turns
    off is ignored."""
    settings = settings or Settings()
    configure_logging(settings.log_level)
    backend = backend or build_backend(settings)
    owned: list[RedisCache | SemanticCache] = []  # built here, so closed here
    if settings.cache_mode == "none":
        exact_cache = None
    elif exact_cache is None and settings.redis_url is not None:
        redis_cache = RedisCache.from_url(settings.redis_url, timeout_s=settings.cache_timeout_s)
        owned.append(redis_cache)
        exact_cache = redis_cache
    elif exact_cache is None:
        exact_cache = MemoryCache(capacity=settings.exact_cache_capacity)
    if settings.cache_mode != "semantic":
        semantic_cache = None
    elif semantic_cache is None:
        built = build_semantic_cache(settings)
        owned.append(built)
        semantic_cache = built
    gateway = Gateway(
        backend=backend,
        exact_cache=exact_cache,
        semantic_cache=semantic_cache,
        ttl_s=settings.cache_ttl_s,
        cache_timeout_s=settings.cache_timeout_s,
        semantic_timeout_s=settings.semantic_timeout_s,
        max_pending_writes=settings.max_pending_writes,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await gateway.drain()
        for cache in owned:
            await cache.aclose()
        await backend.aclose()

    app = FastAPI(title="Kura", lifespan=lifespan)
    app.state.gateway = gateway

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.add_middleware(RequestLogMiddleware, path=CHAT_PATH)

    @app.post(CHAT_PATH)
    async def chat_completions(http_request: Request) -> JSONResponse:
        log = request_log(http_request.scope)
        return await _serve(gateway, await http_request.body(), log)

    return app


async def _serve(gateway: Gateway, body: bytes, log: RequestLog) -> JSONResponse:
    try:
        request = ChatCompletionRequest.model_validate_json(body)
    except ValidationError as exc:
        return _reject(log, f"invalid request body: {exc.error_count()} validation error(s)")
    if request.stream:
        # Streaming (with caching) is a v1.5 feature; refuse rather than half-support it.
        return _reject(log, "stream=true is not supported in Kura v1")

    try:
        result = await gateway.handle(request, log)
    except BackendTimeoutError as exc:
        return _error(log, 504, "upstream_timeout", str(exc))
    except BackendError as exc:
        status = exc.status_code
        if status is not None and 400 <= status < 500:
            # The upstream rejected the request itself (bad input, auth, 429):
            # pass the status through so clients react correctly.
            return _error(log, status, "upstream_error", str(exc))
        return _error(log, 502, "upstream_error", str(exc))

    headers = {CACHE_HEADER: result.outcome.value, REQUEST_ID_HEADER: log.request_id}
    if result.similarity is not None:
        headers[SIMILARITY_HEADER] = f"{result.similarity:.4f}"
    return JSONResponse(result.response.model_dump(mode="json"), headers=headers)


def _reject(log: RequestLog, message: str) -> JSONResponse:
    log.outcome = Outcome.REJECTED
    return _error(log, 400, "invalid_request_error", message)


def _error(log: RequestLog, status: int, error_type: str, message: str) -> JSONResponse:
    log.status = status
    log.error = message
    body = ErrorResponse(error=ErrorDetail(message=message, type=error_type))
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=status,
        headers={REQUEST_ID_HEADER: log.request_id},
    )
