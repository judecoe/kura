import time

import httpx
import pytest

from kura.testing.fake_upstream import DELAY_ENV, create_app
from tests.helpers import chat_request

pytestmark = pytest.mark.anyio


async def _post(delay_s: float | None) -> tuple[httpx.Response, float]:
    transport = httpx.ASGITransport(app=create_app(delay_s=delay_s))
    async with httpx.AsyncClient(transport=transport, base_url="http://up") as client:
        start = time.perf_counter()
        response = await client.post("/v1/chat/completions", json=chat_request("hello"))
        return response, time.perf_counter() - start


async def test_fake_upstream_answers_openai_shape() -> None:
    response, _ = await _post(0)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "answer to: hello"


async def test_delay_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DELAY_ENV, "0.05")
    _, elapsed = await _post(None)
    assert elapsed >= 0.05
