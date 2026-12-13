"""Builders shared across tests."""

from typing import Any

from kura.cache.base import CacheEntry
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
