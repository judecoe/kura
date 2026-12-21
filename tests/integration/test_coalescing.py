"""Request coalescing: identical requests in flight share one backend call."""

import asyncio
from typing import Any

import httpx
import pytest

from kura.api.pipeline import Gateway, GatewayResult, Outcome, RequestLog
from kura.backends.base import BackendError
from kura.backends.fake import FakeBackend
from kura.cache.memory import MemoryCache
from kura.cache.semantic import SemanticCache
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse
from tests.helpers import FakeEmbedder, chat_request, parsed_request, unit
from tests.integration.conftest import LogCapture, client_for, make_app

pytestmark = pytest.mark.anyio

URL = "/v1/chat/completions"


class GatedBackend(FakeBackend):
    """Holds every call until `gate` opens, so a test decides what overlaps."""

    def __init__(self, *, fail_first: bool = False) -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.called = asyncio.Event()
        self.fail_first = fail_first

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        first = self.calls == 0
        self.called.set()
        response = await super().complete(request)
        await self.gate.wait()
        if first and self.fail_first:
            raise BackendError("injected", status_code=500, retryable=True)
        return response


def make_gateway(backend: FakeBackend, semantic: SemanticCache | None = None) -> Gateway:
    return Gateway(
        backend=backend,
        exact_cache=MemoryCache(capacity=100),
        semantic_cache=semantic,
        ttl_s=60.0,
        cache_timeout_s=1.0,
        semantic_timeout_s=1.0,
        max_pending_writes=100,
    )


async def settle() -> None:
    """Let every task run until it has to wait for the gate."""
    for _ in range(100):
        await asyncio.sleep(0)


def start(
    gateway: Gateway, n: int, text: str = "What is a mutex?", **overrides: Any
) -> tuple[list[asyncio.Task[GatewayResult]], list[RequestLog]]:
    logs = [RequestLog(f"r{i}") for i in range(n)]
    request = parsed_request(text, **overrides)
    return [asyncio.create_task(gateway.handle(request, log)) for log in logs], logs


async def test_identical_concurrent_requests_make_one_backend_call(
    request_logs: LogCapture,
) -> None:
    backend = GatedBackend()
    app = make_app(backend)

    async def post(client: httpx.AsyncClient) -> httpx.Response:
        return await client.post(URL, json=chat_request())

    async for client in client_for(app):
        tasks = [asyncio.create_task(post(client)) for _ in range(10)]
        await backend.called.wait()
        await settle()
        backend.gate.set()
        responses = await asyncio.gather(*tasks)

    assert backend.calls == 1
    outcomes = sorted(r.headers["x-kura-cache"] for r in responses)
    assert outcomes == ["coalesced"] * 9 + ["miss"]
    assert len({r.json()["id"] for r in responses}) == 10  # each looks like its own response
    assert len({str(r.json()["choices"]) for r in responses}) == 1

    waiters = [e for e in request_logs.events if e["outcome"] == "coalesced"]
    [leader] = [e for e in request_logs.events if e["outcome"] == "miss"]
    assert leader["billed"] is True
    assert leader["overhead_ms"] is not None
    for event in waiters:
        assert event["billed"] is False
        assert event["leader_outcome"] == "miss"
        assert event["prompt_tokens"] == leader["prompt_tokens"]
        assert event["overhead_ms"] is None
        assert "coalesce_wait" in event["stages_ms"]


async def test_different_requests_are_not_coalesced() -> None:
    backend = GatedBackend()
    gateway = make_gateway(backend)
    tasks = [
        *start(gateway, 1)[0],
        *start(gateway, 1, "what is a mutex?")[0],  # the key is byte-exact
        *start(gateway, 1, max_tokens=5)[0],  # another namespace
    ]
    await settle()
    assert backend.calls == 3
    backend.gate.set()
    assert [r.outcome for r in await asyncio.gather(*tasks)] == [Outcome.MISS] * 3


async def test_bypassed_requests_are_not_coalesced() -> None:
    backend = GatedBackend()
    tasks, _ = start(make_gateway(backend), 3, temperature=0.7)
    backend.gate.set()
    assert [r.outcome for r in await asyncio.gather(*tasks)] == [Outcome.BYPASS] * 3
    assert backend.calls == 3


async def test_failed_leader_sends_each_waiter_to_the_backend() -> None:
    backend = GatedBackend(fail_first=True)
    gateway = make_gateway(backend)
    tasks, logs = start(gateway, 4)
    await settle()
    assert backend.calls == 1
    backend.gate.set()
    leader, *waiters = await asyncio.gather(*tasks, return_exceptions=True)

    assert isinstance(leader, BackendError)
    assert [w.outcome for w in waiters if isinstance(w, GatewayResult)] == [Outcome.MISS] * 3
    assert backend.calls == 4
    assert all(log.billed for log in logs)
    assert gateway._flights == {}


async def test_cancelled_leader_does_not_strand_waiters() -> None:
    backend = GatedBackend()
    gateway = make_gateway(backend)
    (leader, waiter), _ = start(gateway, 2)
    await settle()
    leader.cancel()
    await settle()
    assert backend.calls == 2  # the waiter went to the backend itself
    backend.gate.set()
    assert (await waiter).outcome is Outcome.MISS
    with pytest.raises(asyncio.CancelledError):
        await leader
    assert gateway._flights == {}


async def test_cancelled_waiter_affects_nobody_else() -> None:
    backend = GatedBackend()
    gateway = make_gateway(backend)
    (leader, quitter, waiter), _ = start(gateway, 3)
    await settle()
    quitter.cancel()
    await settle()
    backend.gate.set()
    assert (await leader).outcome is Outcome.MISS
    assert (await waiter).outcome is Outcome.COALESCED
    assert quitter.cancelled()
    assert backend.calls == 1


async def test_waiters_on_a_semantic_hit_report_it() -> None:
    """They were served a semantic match too, so the log must be able to count
    them if that match was wrong."""
    release = asyncio.Event()

    class GatedEmbedder(FakeEmbedder):
        async def embed(self, text: str) -> Any:
            if text == "paraphrase":
                await release.wait()
            return await super().embed(text)

    vectors = {"original": unit(1.0), "paraphrase": unit(0.96, 0.28)}
    semantic = SemanticCache(GatedEmbedder(vectors), threshold=0.9, capacity=10)
    backend = FakeBackend()
    gateway = make_gateway(backend, semantic)
    await start(gateway, 1, "original")[0][0]
    await gateway.drain()

    tasks, logs = start(gateway, 3, "paraphrase")
    await settle()
    release.set()
    leader, *waiters = await asyncio.gather(*tasks)
    await semantic.aclose()

    assert leader.outcome is Outcome.SEMANTIC_HIT
    assert backend.calls == 1  # only "original"
    for result, log in zip(waiters, logs[1:], strict=True):
        assert result.outcome is Outcome.COALESCED
        assert result.similarity == log.similarity == pytest.approx(0.96)
        assert log.leader_outcome is Outcome.SEMANTIC_HIT


async def test_nothing_is_kept_after_requests_finish() -> None:
    backend = GatedBackend()
    gateway = make_gateway(backend)
    tasks = [t for i in range(20) for t in start(gateway, 2, f"prompt {i}")[0]]
    await settle()
    assert len(gateway._flights) == 20
    backend.gate.set()
    await asyncio.gather(*tasks)
    assert gateway._flights == {}
    assert backend.calls == 20
