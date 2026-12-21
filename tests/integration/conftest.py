import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from kura.api.app import create_app
from kura.backends.base import Backend
from kura.cache.base import Cache
from kura.config import Settings
from kura.obs import JsonFormatter


class LogCapture(logging.Handler):
    """Collects request log lines as parsed JSON, exactly as they'd be written."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(JsonFormatter())
        self.events: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(json.loads(self.format(record)))

    @property
    def last(self) -> dict[str, Any]:
        return self.events[-1]


@pytest.fixture
def request_logs() -> Iterator[LogCapture]:
    handler = LogCapture()
    logger = logging.getLogger("kura.request")
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


def make_app(
    backend: Backend,
    exact_cache: Cache | None = None,
    semantic_cache: Cache | None = None,
    **settings: Any,
) -> FastAPI:
    defaults: dict[str, Any] = {"backend": "fake", "cache_timeout_s": 0.05}
    return create_app(
        Settings(**{**defaults, **settings}),
        backend=backend,
        exact_cache=exact_cache,
        semantic_cache=semantic_cache,
    )


async def client_for(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://kura") as client:
        yield client
