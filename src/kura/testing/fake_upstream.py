"""A fake OpenAI-compatible upstream server with a fixed response delay.

Benchmarks put it behind the gateway so the gateway's real HTTP client path is
exercised, and call it directly for the no-gateway baseline.

Run: KURA_FAKE_UPSTREAM_DELAY_S=0.05 uv run uvicorn kura.testing.fake_upstream:create_app --factory
"""

from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from kura.backends.fake import FakeBackend
from kura.schemas import ChatCompletionRequest

DELAY_ENV = "KURA_FAKE_UPSTREAM_DELAY_S"


def create_app(delay_s: float | None = None) -> FastAPI:
    """Build the fake upstream. delay_s defaults to $KURA_FAKE_UPSTREAM_DELAY_S, else 0."""
    if delay_s is None:
        delay_s = float(os.environ.get(DELAY_ENV, "0"))
    backend = FakeBackend(delay_s=delay_s)
    app = FastAPI(title="Kura fake upstream")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(http_request: Request) -> JSONResponse:
        request = ChatCompletionRequest.model_validate_json(await http_request.body())
        backend.requests.clear()  # don't accumulate requests over a long benchmark
        response = await backend.complete(request)
        return JSONResponse(response.model_dump(mode="json"))

    return app
