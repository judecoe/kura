"""ASGI middleware that times each chat request end to end and emits its log line.

Timing lives here, not in the endpoint, so it covers everything the gateway
process does for a request: reading and validating the body, the pipeline,
and serializing and sending the response. It starts when the request enters
the app and stops when the final response body message has been handed to the
server. It does not cover uvicorn's HTTP parsing or socket I/O.
The benchmark's client-side A/B cross-check covers those.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kura.api.pipeline import RequestLog

_STATE_KEY = "kura_log"


def request_log(scope: Scope) -> RequestLog:
    """The RequestLog the middleware attached to this request."""
    log: RequestLog = scope["state"][_STATE_KEY]
    return log


class RequestLogMiddleware:
    """Attach a RequestLog to requests for `path`, time them, emit one line each."""

    def __init__(self, app: ASGIApp, *, path: str) -> None:
        self.app = app
        self.path = path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != self.path:
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        log = RequestLog(request_id=uuid.uuid4().hex)
        state: dict[str, Any] = scope.setdefault("state", {})
        state[_STATE_KEY] = log
        done = False

        def finish() -> None:
            nonlocal done
            if not done:
                done = True
                log.finish((time.perf_counter() - start) * 1000)
                log.emit()

        async def send_and_time(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finish()

        try:
            await self.app(scope, receive, send_and_time)
        except Exception as exc:
            log.status = 500
            log.error = f"unhandled: {type(exc).__name__}: {exc}"
            raise
        finally:
            finish()
