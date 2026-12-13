"""The cacheability boundary: decide whether a request may use the cache.

v1 caches only stateless, single-turn, temperature-0 requests. The rule is
conservative by construction: a request is cacheable only if every field it
carries is understood. Anything unknown bypasses, because a field the key
ignores could change the answer and turn a cache hit into a wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from kura.keys import NO_SYSTEM_PROMPT, CacheKey, Namespace, system_prompt_digest
from kura.schemas import ChatCompletionRequest, ChatMessage


class BypassReason(StrEnum):
    """Why a request skipped the cache. Logged with every bypass."""

    # Set by the pipeline, not classify():
    CACHE_DISABLED = "cache_disabled"  # cache_mode=none (the no-cache baseline)
    UNPINNED_MODEL = "unpinned_model"  # no pinned identity in config
    UNRECOGNIZED_FIELD = "unrecognized_field"
    STREAMING = "streaming"  # streaming with caching is v1.5
    TEMPERATURE_NOT_ZERO = "temperature_not_zero"  # includes omitted: OpenAI's default is 1
    MULTIPLE_CHOICES = "multiple_choices"
    TOOLS = "tools"
    LOGPROBS = "logprobs"
    NO_USER_MESSAGE = "no_user_message"
    MULTI_TURN = "multi_turn"
    NON_TEXT_CONTENT = "non_text_content"
    MULTI_PART_CONTENT = "multi_part_content"


# Fields that change the output. They go into the namespace when present.
GENERATION_FIELDS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
)
# Fields that classify() gates on; when they pass, they don't change the output.
GATED_FIELDS: frozenset[str] = frozenset({"stream", "n", "tools", "tool_choice", "logprobs"})
# Fields that are part of the key by other means, or don't affect output.
STRUCTURAL_FIELDS: frozenset[str] = frozenset({"model", "messages", "response_format", "user"})

_SYSTEM_ROLES = frozenset({"system", "developer"})


@dataclass(frozen=True)
class Cacheable:
    """The request may use the cache under this key."""

    key: CacheKey


@dataclass(frozen=True)
class Bypass:
    """The request must skip the cache."""

    reason: BypassReason
    detail: str = ""


def classify(request: ChatCompletionRequest, model_identity: str) -> Cacheable | Bypass:
    """Decide whether a request may use the cache and, if so, build its key.

    Pure function: no I/O, no clock, no config. The request is cacheable only if:
    - it carries no unrecognized fields (top level or per message);
    - stream is not true, n is unset or 1, there are no tools, logprobs is not true;
    - temperature is explicitly 0;
    - messages are at most one leading system/developer message plus exactly one
      user message;
    - every message's content is a string or exactly one text part.
    Checks run in a fixed order, and the first failure is the reported reason.
    """
    unknown = _unrecognized_fields(request)
    if unknown:
        return Bypass(BypassReason.UNRECOGNIZED_FIELD, ",".join(unknown))
    if request.stream:
        return Bypass(BypassReason.STREAMING)
    if request.temperature != 0:
        detail = "unset" if request.temperature is None else str(request.temperature)
        return Bypass(BypassReason.TEMPERATURE_NOT_ZERO, detail)
    if request.n not in (None, 1):
        return Bypass(BypassReason.MULTIPLE_CHOICES, str(request.n))
    if request.tools is not None or request.tool_choice is not None:
        return Bypass(BypassReason.TOOLS)
    if request.logprobs:
        return Bypass(BypassReason.LOGPROBS)

    shape = _single_turn(request.messages)
    if isinstance(shape, Bypass):
        return shape
    system, user = shape

    user_text = _text_of(user)
    if isinstance(user_text, Bypass):
        return user_text
    if system is None:
        system_digest = NO_SYSTEM_PROMPT
    else:
        system_text = _text_of(system)
        if isinstance(system_text, Bypass):
            return system_text
        system_digest = system_prompt_digest(system.role, system_text)

    namespace = Namespace.build(
        model_identity=model_identity,
        system_prompt_sha256=system_digest,
        generation={name: getattr(request, name) for name in GENERATION_FIELDS},
        response_format=request.response_format,
    )
    return Cacheable(CacheKey(namespace, user_text))


def _unrecognized_fields(request: ChatCompletionRequest) -> list[str]:
    names = sorted(request.model_extra or {})
    for i, message in enumerate(request.messages):
        names.extend(f"messages[{i}].{name}" for name in sorted(message.model_extra or {}))
    return names


def _single_turn(messages: list[ChatMessage]) -> tuple[ChatMessage | None, ChatMessage] | Bypass:
    """Split messages into (optional leading system message, the one user message)."""
    system: ChatMessage | None = None
    rest = messages
    if rest and rest[0].role in _SYSTEM_ROLES:
        system, rest = rest[0], rest[1:]
    roles = [m.role for m in rest]
    if "user" not in roles:
        return Bypass(BypassReason.NO_USER_MESSAGE)
    if roles != ["user"]:
        return Bypass(BypassReason.MULTI_TURN, ",".join(m.role for m in messages))
    return system, rest[0]


def _text_of(message: ChatMessage) -> str | Bypass:
    """The message's text, if it is a plain string or exactly one text part.

    Multiple text parts bypass rather than being joined: whether a model sees
    ["a", "b"] the same as "ab" or "a b" is provider-specific, and guessing
    wrong would make two different requests share a key.
    """
    content: Any = message.content
    if isinstance(content, str):
        return content
    if content is None:
        return Bypass(BypassReason.NON_TEXT_CONTENT, f"{message.role} content is null")
    types = [part.get("type") for part in content]
    if any(t != "text" for t in types):
        return Bypass(BypassReason.NON_TEXT_CONTENT, ",".join(map(str, types)))
    if len(content) != 1:
        return Bypass(BypassReason.MULTI_PART_CONTENT, f"{len(content)} text parts")
    [part] = content
    text = part.get("text")
    if set(part) != {"type", "text"} or not isinstance(text, str):
        return Bypass(BypassReason.NON_TEXT_CONTENT, "malformed text part")
    return text
