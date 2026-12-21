"""Builders shared across tests."""

import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from kura.cache.base import CacheEntry
from kura.cache.redis_exact import RedisCache
from kura.embedding import Vector
from kura.keys import NO_SYSTEM_PROMPT, CacheKey, Namespace
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse


def namespace(model: str = "fake:fake-model@1", **generation: Any) -> Namespace:
    return Namespace.build(
        model_identity=model,
        system_prompt_sha256=NO_SYSTEM_PROMPT,
        generation={"temperature": 0.0, **generation},
        response_format=None,
    )


def key(prompt: str = "What is a mutex?", ns: Namespace | None = None) -> CacheKey:
    return CacheKey(ns if ns is not None else namespace(), prompt)


def response(text: str = "A lock.", response_id: str = "r-1") -> ChatCompletionResponse:
    return ChatCompletionResponse.model_validate(
        {
            "id": response_id,
            "created": 0,
            "model": "fake:fake-model@1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        }
    )


def entry(
    text: str = "A lock.",
    *,
    prompt: str = "What is a mutex?",
    created_at: float = 1000.0,
    ttl_s: float = 60.0,
) -> CacheEntry:
    return CacheEntry(response(text), prompt, created_at, created_at + ttl_s)


def unit(*values: float) -> Vector:
    """A unit vector pointing along `values`, padded with zeros to 64 dimensions."""
    v = np.zeros(64, dtype=np.float32)
    v[: len(values)] = values
    out: Vector = v / np.linalg.norm(v)
    return out


class FakeEmbedder:
    """Looks prompts up in `vectors`. Any other prompt gets its own fixed random
    direction, which in 64 dimensions is never close to another one."""

    dim = 64

    def __init__(self, vectors: Mapping[str, Vector | None] | None = None) -> None:
        self.vectors = dict(vectors or {})
        self.calls: list[str] = []

    async def embed(self, text: str) -> Vector | None:
        self.calls.append(text)
        if text in self.vectors:
            return self.vectors[text]
        seed = int.from_bytes(text.encode()[:64].ljust(1, b"0"), "big")
        return unit(*np.random.default_rng(seed).normal(size=64))

    async def aclose(self) -> None:
        return None


def redis_cache(
    url: str, *, clock: Callable[[], float] = time.time, timeout_s: float = 1.0
) -> RedisCache:
    """A RedisCache with its own random key prefix, so tests never see each
    other's entries and never need to flush a database. Keys expire via TTL."""
    prefix = f"kura-test:{uuid.uuid4().hex}:"
    return RedisCache.from_url(url, timeout_s=timeout_s, key_prefix=prefix, clock=clock)


def chat_request(text: str = "What is a mutex?", **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
    }
    body.update(overrides)
    return body


def parsed_request(text: str = "What is a mutex?", **overrides: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(chat_request(text, **overrides))
