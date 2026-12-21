"""Gateway settings, read from KURA_* environment variables.

Example:
    KURA_BACKEND=local
    KURA_LOCAL_BASE_URL=http://localhost:11434/v1
    KURA_MODELS='{"qwen2.5:7b": "ollama:qwen2.5:7b@sha256:..."}'
    KURA_REDIS_URL=redis://127.0.0.1:6379/0
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    cache_mode: Literal["none", "exact"] = "exact"  # "semantic" arrives in week 2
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

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
