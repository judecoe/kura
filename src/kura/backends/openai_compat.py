"""Backend for any server that speaks the OpenAI chat-completions API.

Used for the local backend (Ollama, llama.cpp server and vLLM all expose
/v1/chat/completions) and for any paid API with the same wire format.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx
from pydantic import ValidationError

from kura.backends.base import BackendError, BackendTimeoutError
from kura.schemas import ChatCompletionRequest, ChatCompletionResponse

# httpx's pool checks every connection it holds on each request, so one large pool is
# slow: with 64 open connections it managed about 125 requests/s. Several small ones
# stay fast. Idle connections are kept up to the maximum, because each closed one holds
# its local port for a while (about 30 s on macOS), and ports run out under load.
CLIENTS = 8
CONNECTIONS_PER_CLIENT = 16
MAX_CONNECTIONS = CLIENTS * CONNECTIONS_PER_CLIENT  # past this, requests wait

_MAX_ERROR_CHARS = 500


class OpenAICompatibleBackend:
    """Forwards requests unchanged to `{base_url}/chat/completions`."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        models: Mapping[str, str],
        timeout_s: float,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """`models` maps requested model names to pinned identities (see
        Backend.model_identity). `client` is injectable for tests; when given,
        its base_url/auth/timeout are used as-is and aclose() leaves it open."""
        self._name = name
        self._models = dict(models)
        self._owns_client = client is None
        if client is None:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            tls = httpx.create_ssl_context()  # slow to build, so shared
            self._clients = [
                httpx.AsyncClient(
                    base_url=base_url.rstrip("/"),
                    headers=headers,
                    timeout=httpx.Timeout(timeout_s),
                    limits=httpx.Limits(
                        max_connections=CONNECTIONS_PER_CLIENT,
                        max_keepalive_connections=CONNECTIONS_PER_CLIENT,
                    ),
                    verify=tls,
                )
                for _ in range(CLIENTS)
            ]
        else:
            self._clients = [client]
        self._in_flight = [0] * len(self._clients)  # calls running on each client

    @property
    def name(self) -> str:
        return self._name

    def model_identity(self, requested_model: str) -> str | None:
        return self._models.get(requested_model)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        try:
            response = await self._post(request)
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(f"{self._name}: timed out ({type(exc).__name__})") from exc
        except httpx.TransportError as exc:
            raise BackendError(
                f"{self._name}: transport error ({type(exc).__name__}: {exc})",
                status_code=None,
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            status = response.status_code
            raise BackendError(
                f"{self._name}: HTTP {status}: {_error_message(response)}",
                status_code=status,
                retryable=status == 429 or status >= 500,
            )
        try:
            return ChatCompletionResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise BackendError(
                f"{self._name}: invalid response body ({exc.error_count()} errors)",
                status_code=None,
                retryable=False,
            ) from exc

    async def _post(self, request: ChatCompletionRequest) -> httpx.Response:
        """Send the request on the least busy client. Ties go to the first, so light
        load keeps reusing the same few connections."""
        i = self._in_flight.index(min(self._in_flight))
        self._in_flight[i] += 1
        try:
            return await self._clients[i].post("/chat/completions", json=request.wire_body())
        finally:
            self._in_flight[i] -= 1

    async def aclose(self) -> None:
        if self._owns_client:
            for client in self._clients:
                await client.aclose()


def _error_message(response: httpx.Response) -> str:
    """The upstream's OpenAI-style error message if present, else the truncated body."""
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.text[:_MAX_ERROR_CHARS]
    return str(message)[:_MAX_ERROR_CHARS]
