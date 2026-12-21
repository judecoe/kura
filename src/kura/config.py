"""Gateway settings, read from KURA_* environment variables.

Example:
    KURA_BACKEND=local
    KURA_LOCAL_BASE_URL=http://localhost:11434/v1
    KURA_MODELS='{"qwen2.5:7b": "ollama:qwen2.5:7b@sha256:..."}'
    KURA_REDIS_URL=redis://127.0.0.1:6379/0
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from kura.embedding import ModelName


class Settings(BaseSettings):
    """All gateway configuration. Every limit is explicit, so nothing grows unbounded."""

    model_config = SettingsConfigDict(env_prefix="KURA_", extra="forbid")

    # Backend
    backend: Literal["fake", "local"] = "local"
    backend_timeout_s: float = Field(default=60.0, gt=0)
    local_base_url: str = "http://localhost:11434/v1"
    # Requested model name -> pinned identity used in the namespace. Requests
    # for models not listed here are served but bypass the cache.
    models: dict[str, str] = Field(default_factory=dict)
    fake_delay_s: float = Field(default=0.0, ge=0)  # FakeBackend only (tests, benchmarks)

    # Cache
    # "semantic" is the exact cache plus the semantic one.
    cache_mode: Literal["none", "exact", "semantic"] = "exact"
    cache_ttl_s: float = Field(default=3600.0, gt=0)
    # Redis for the exact-match cache; unset means in-process memory. Use
    # 127.0.0.1, not localhost: on Windows localhost tries IPv6 first, which takes
    # about 2 s to fail, so every lookup would hit cache_timeout_s.
    redis_url: str | None = None
    # In-memory cache only. With Redis, the server's maxmemory sets the bound.
    exact_cache_capacity: int = Field(default=10_000, ge=1)
    # Time limit per cache operation; past it the request falls through to the backend.
    cache_timeout_s: float = Field(default=0.010, gt=0)
    # Cache writes run after the response is returned. Past this many in flight,
    # new writes are dropped (and logged) instead of queueing without bound.
    max_pending_writes: int = Field(default=1000, ge=1)

    # Semantic cache. The threshold has no default on purpose: a guess would
    # silently serve wrong answers. It is only valid for the model it was tuned on.
    semantic_threshold: float | None = Field(default=None, gt=0, le=1)
    semantic_capacity: int = Field(default=10_000, ge=1)  # entries across all namespaces
    # Its own limit, because embedding takes longer than a Redis lookup.
    semantic_timeout_s: float = Field(default=0.100, gt=0)
    embed_model: ModelName = "bge-small-en-v1.5"
    # Prompts embedded at once, and threads per embedding. Keep the product at or
    # below the number of physical cores: the defaults suit 6. Going over it made
    # p95 overhead two to three times worse.
    embed_workers: int = Field(default=2, ge=1)
    embed_threads: int = Field(default=3, ge=0)  # 0: one per core

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def _semantic_mode_needs_a_threshold(self) -> Self:
        if self.cache_mode == "semantic" and self.semantic_threshold is None:
            raise ValueError("cache_mode=semantic needs KURA_SEMANTIC_THRESHOLD")
        return self
