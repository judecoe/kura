"""Backend abstraction: something that answers a chat-completions request.

Backends speak the gateway's wire types (ChatCompletionRequest in,
ChatCompletionResponse out) and translate internally if their provider uses a
different shape. One backend is active per gateway, chosen by config. Choosing
per request would be routing, which is v2.
"""

from __future__ import annotations

from typing import Protocol

from kura.schemas import ChatCompletionRequest, ChatCompletionResponse


class BackendError(Exception):
    """A backend call failed. Never cached; returned to the client as an
    OpenAI-style error.

    status_code is the upstream HTTP status, or None if no response arrived
    (connection error, invalid response body). retryable marks failures a
    retry might fix (5xx, 429, transport errors); v1 never retries, but v1.5 will.
    """

    def __init__(self, message: str, *, status_code: int | None, retryable: bool) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class BackendTimeoutError(BackendError):
    """The backend did not answer within its time limit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=None, retryable=True)


class Backend(Protocol):
    """A model backend. Implementations: FakeBackend, LocalBackend, and the paid-API backend."""

    @property
    def name(self) -> str:
        """Short identifier used in logs, e.g. "local"."""
        ...

    def model_identity(self, requested_model: str) -> str | None:
        """The pinned model+version for a requested model name, or None if unpinned.

        The namespace needs it before the call, so it comes from config rather
        than from the response. None means the alias could silently change
        meaning, so the request must bypass the cache.
        """
        ...

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send one non-streaming completion and return the validated response.

        Raises BackendError (or BackendTimeoutError) on any failure, including
        an unparseable response. Never retries in v1.
        """
        ...

    async def aclose(self) -> None:
        """Release connections. Safe to call more than once."""
        ...
