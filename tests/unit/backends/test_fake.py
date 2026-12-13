import time

import pytest

from kura.backends.base import Backend, BackendError, BackendTimeoutError
from kura.backends.fake import FakeBackend
from kura.schemas import ChatCompletionRequest

pytestmark = pytest.mark.anyio


def request(text: str = "What is a mutex?", model: str = "fake-model") -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0}
    )


def test_fake_satisfies_backend_protocol() -> None:
    backend: Backend = FakeBackend()
    assert backend.name == "fake"


def test_model_identity_pinned_and_unpinned() -> None:
    backend = FakeBackend(models={"m": "fake:m@2"})
    assert backend.model_identity("m") == "fake:m@2"
    assert backend.model_identity("other") is None


async def test_complete_returns_openai_shaped_response() -> None:
    backend = FakeBackend()
    resp = await backend.complete(request("hello there"))
    assert resp.choices[0].message.content == "answer to: hello there"
    assert resp.model == "fake:fake-model@1"
    assert resp.usage is not None
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens
    assert backend.calls == 1


async def test_response_ids_are_unique() -> None:
    backend = FakeBackend()
    ids = {(await backend.complete(request())).id for _ in range(3)}
    assert len(ids) == 3


async def test_custom_answer() -> None:
    backend = FakeBackend(answer=lambda r: "42")
    assert (await backend.complete(request())).choices[0].message.content == "42"


async def test_configured_error_is_raised_and_call_is_recorded() -> None:
    backend = FakeBackend(error=BackendError("boom", status_code=503, retryable=True))
    with pytest.raises(BackendError, match="boom") as exc:
        await backend.complete(request())
    assert exc.value.status_code == 503
    assert backend.calls == 1


async def test_delay_is_applied() -> None:
    backend = FakeBackend(delay_s=0.02)
    start = time.perf_counter()
    await backend.complete(request())
    assert time.perf_counter() - start >= 0.02


def test_timeout_error_is_retryable_backend_error() -> None:
    err = BackendTimeoutError("slow")
    assert isinstance(err, BackendError)
    assert err.retryable
    assert err.status_code is None
