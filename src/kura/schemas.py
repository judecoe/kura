"""OpenAI chat-completions wire format (the subset Kura understands).

Every model keeps unknown fields (extra="allow") instead of dropping them, so
that (a) requests are forwarded to the backend unchanged and (b) the boundary
check can see a field it doesn't recognize and bypass the cache. A field the
gateway silently dropped could change the backend's output without changing
the cache key, which would serve wrong answers.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "developer", "user", "assistant", "tool"]


class _Open(BaseModel):
    """Base for wire models: keep unknown fields, validate known ones."""

    model_config = ConfigDict(extra="allow")


class ChatMessage(_Open):
    """One message in a chat-completions request."""

    role: Role
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(_Open):
    """A chat-completions request body.

    Only fields that change the output or the response shape are modeled.
    Anything else lands in `model_extra`.
    """

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    n: int | None = None
    stream: bool | None = None
    logprobs: bool | None = None
    user: str | None = None  # end-user id for abuse tracking; does not change output

    def wire_body(self) -> dict[str, Any]:
        """The body to forward to an OpenAI-compatible backend: every field the
        client sent, including unknown ones, minus fields left unset."""
        return self.model_dump(exclude_unset=True)


class Usage(_Open):
    """Token usage as reported by the backend."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ResponseMessage(_Open):
    role: str
    content: str | None = None


class Choice(_Open):
    index: int
    message: ResponseMessage
    finish_reason: str | None = None


class ChatCompletionResponse(_Open):
    """A non-streaming chat-completions response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice] = Field(min_length=1)
    usage: Usage | None = None


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None


class ErrorResponse(BaseModel):
    """OpenAI-style error body, so existing clients parse gateway errors."""

    error: ErrorDetail
