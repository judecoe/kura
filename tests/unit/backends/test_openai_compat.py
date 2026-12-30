import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from kura.backends.base import Backend, BackendError, BackendTimeoutError
from kura.backends.openai_compat import CLIENTS, OpenAICompatibleBackend
from kura.schemas import ChatCompletionRequest

pytestmark = pytest.mark.anyio

OK_BODY: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "qwen2.5:7b",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Hi."}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


def request(**extra: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "qwen2.5:7b",
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0,
            **extra,
        }
    )


def backend(handler: Callable[[httpx.Request], httpx.Response]) -> OpenAICompatibleBackend:
    client = httpx.AsyncClient(
        base_url="http://upstream/v1", transport=httpx.MockTransport(handler)
    )
    return OpenAICompatibleBackend(
        name="local",
        base_url="http://unused",
        models={"qwen2.5:7b": "ollama:qwen2.5:7b@sha256:abc"},
        timeout_s=1.0,
        client=client,
    )


def test_satisfies_backend_protocol() -> None:
    b: Backend = backend(lambda r: httpx.Response(200, json=OK_BODY))
    assert b.name == "local"
    assert b.model_identity("qwen2.5:7b") == "ollama:qwen2.5:7b@sha256:abc"
    assert b.model_identity("llama3") is None


async def test_forwards_body_unchanged_including_unknown_fields() -> None:
    seen: list[httpx.Request] = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append(r)
        return httpx.Response(200, json=OK_BODY)

    resp = await backend(handler).complete(request(logit_bias={"1": 2}))
    assert resp.choices[0].message.content == "Hi."
    [sent] = seen
    assert sent.method == "POST"
    assert sent.url == "http://upstream/v1/chat/completions"
    assert json.loads(sent.content) == {
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.0,
        "logit_bias": {"1": 2},
    }


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(400, False), (401, False), (404, False), (429, True), (500, True), (503, True)],
)
async def test_http_errors_map_to_backend_error(status: int, retryable: bool) -> None:
    b = backend(lambda r: httpx.Response(status, json={"error": {"message": "nope", "type": "x"}}))
    with pytest.raises(BackendError) as exc:
        await b.complete(request())
    assert exc.value.status_code == status
    assert exc.value.retryable is retryable
    assert "nope" in str(exc.value)


async def test_non_json_error_body_is_truncated_into_message() -> None:
    b = backend(lambda r: httpx.Response(502, text="x" * 2000))
    with pytest.raises(BackendError) as exc:
        await b.complete(request())
    assert len(str(exc.value)) < 600


async def test_timeout_maps_to_backend_timeout() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=r)

    with pytest.raises(BackendTimeoutError):
        await backend(handler).complete(request())


async def test_connection_error_is_retryable_without_status() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    with pytest.raises(BackendError) as exc:
        await backend(handler).complete(request())
    assert exc.value.status_code is None
    assert exc.value.retryable


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        json.dumps({**OK_BODY, "choices": []}).encode(),
        json.dumps({"id": "x"}).encode(),
    ],
)
async def test_invalid_success_body_is_backend_error(body: bytes) -> None:
    b = backend(lambda r: httpx.Response(200, content=body))
    with pytest.raises(BackendError, match="invalid response body") as exc:
        await b.complete(request())
    assert exc.value.retryable is False


async def test_owned_client_sends_bearer_token_and_closes() -> None:
    b = OpenAICompatibleBackend(
        name="paid", base_url="http://upstream/v1/", models={}, timeout_s=1.0, api_key="sk-test"
    )
    clients = b._clients
    for client in clients:
        assert client.headers["Authorization"] == "Bearer sk-test"
        assert str(client.base_url) == "http://upstream/v1/"
    await b.aclose()
    assert all(client.is_closed for client in clients)


async def test_calls_go_to_the_least_busy_client() -> None:
    release, all_sent = asyncio.Event(), asyncio.Event()
    used: list[int] = []

    def client(i: int) -> httpx.AsyncClient:
        async def handler(r: httpx.Request) -> httpx.Response:
            used.append(i)
            if len(used) == 2 * CLIENTS:
                all_sent.set()
            await release.wait()
            return httpx.Response(200, json=OK_BODY)

        return httpx.AsyncClient(
            base_url="http://upstream/v1", transport=httpx.MockTransport(handler)
        )

    b = OpenAICompatibleBackend(name="x", base_url="http://u", models={}, timeout_s=1.0)
    await b.aclose()
    b._clients = [client(i) for i in range(CLIENTS)]
    n = CLIENTS
    calls = [asyncio.create_task(b.complete(request())) for _ in range(2 * n)]
    async with asyncio.timeout(5):
        await all_sent.wait()
    assert sorted(used) == sorted([*range(n), *range(n)])
    calls[3].cancel()  # must not count as busy forever
    release.set()
    await asyncio.gather(*calls, return_exceptions=True)
    assert b._in_flight == [0] * n


async def test_injected_client_is_not_closed() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    b = OpenAICompatibleBackend(
        name="x", base_url="http://u", models={}, timeout_s=1.0, client=client
    )
    await b.aclose()
    assert not client.is_closed
    await client.aclose()
