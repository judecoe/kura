"""A deterministic in-process backend for tests and overhead benchmarks.

Benchmarks use a fixed delay so gateway overhead can be measured without
model-latency noise drowning it out.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Mapping

from kura.backends.base import BackendError
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse

AnswerFn = Callable[[ChatCompletionRequest], str]


def echo_answer(request: ChatCompletionRequest) -> str:
    """Default answer: names the last message, so tests can tell answers apart."""
    content = request.messages[-1].content
    return f"answer to: {content if isinstance(content, str) else '<parts>'}"


class FakeBackend:
    """Backend whose latency, answers and failures are set by the test."""

    def __init__(
        self,
        *,
        models: Mapping[str, str] | None = None,
        delay_s: float = 0.0,
        answer: AnswerFn = echo_answer,
        error: BackendError | None = None,
    ) -> None:
        self._models = dict(models if models is not None else {"fake-model": "fake:fake-model@1"})
        self.delay_s = delay_s
        self.answer = answer
        self.error = error
        self.requests: list[ChatCompletionRequest] = []
        self._ids = itertools.count(1)

    @property
    def name(self) -> str:
        return "fake"

    @property
    def calls(self) -> int:
        """Number of complete() calls so far, including failed ones."""
        return len(self.requests)

    def model_identity(self, requested_model: str) -> str | None:
        return self._models.get(requested_model)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.requests.append(request)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        text = self.answer(request)
        prompt_tokens = sum(len(str(m.content).split()) for m in request.messages)
        completion_tokens = len(text.split())
        return ChatCompletionResponse.model_validate(
            {
                "id": f"fake-{next(self._ids)}",
                "created": 0,
                "model": self._models.get(request.model, request.model),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )

    async def aclose(self) -> None:
        return None
