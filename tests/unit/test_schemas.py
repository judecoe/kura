from typing import Any

import pytest
from pydantic import ValidationError

from kura.schemas import ChatCompletionRequest, ChatCompletionResponse

OPENAI_REQUEST: dict[str, Any] = {
    "model": "gpt-test",
    "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
    ],
    "temperature": 0,
    "max_tokens": 64,
    "stop": ["\n"],
    "response_format": {"type": "json_object"},
    "user": "u-123",
}

OPENAI_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-abc",
    "object": "chat.completion",
    "created": 1765500000,
    "model": "gpt-test-2026-01-01",
    "system_fingerprint": "fp_1",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello.", "refusal": None},
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 2,
        "total_tokens": 14,
        "prompt_tokens_details": {"cached_tokens": 0},
    },
}


def test_request_parses_typical_openai_body() -> None:
    req = ChatCompletionRequest.model_validate(OPENAI_REQUEST)
    assert req.temperature == 0.0
    assert isinstance(req.temperature, float)
    assert req.messages[1].content == [{"type": "text", "text": "Hi"}]
    assert req.model_extra == {}


def test_request_keeps_unknown_fields() -> None:
    req = ChatCompletionRequest.model_validate({**OPENAI_REQUEST, "logit_bias": {"50256": -100}})
    assert req.model_extra == {"logit_bias": {"50256": -100}}


def test_message_keeps_unknown_fields() -> None:
    body = {**OPENAI_REQUEST, "messages": [{"role": "user", "content": "x", "name": "bob"}]}
    req = ChatCompletionRequest.model_validate(body)
    assert req.messages[0].model_extra == {"name": "bob"}


def test_wire_body_round_trips_including_unknown_fields() -> None:
    body = {**OPENAI_REQUEST, "logit_bias": {"1": 2}}
    assert ChatCompletionRequest.model_validate(body).wire_body() == {
        **body,
        "temperature": 0.0,
    }


def test_wire_body_omits_unset_fields() -> None:
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    assert ChatCompletionRequest.model_validate(body).wire_body() == body


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "x"}]},
        {"model": "m", "messages": []},
        {"model": "m", "messages": [{"role": "robot", "content": "x"}]},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": "hot"},
    ],
)
def test_request_rejects_invalid_bodies(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(body)


def test_response_parses_and_keeps_unknown_fields() -> None:
    resp = ChatCompletionResponse.model_validate(OPENAI_RESPONSE)
    assert resp.choices[0].message.content == "Hello."
    assert resp.usage is not None
    assert resp.usage.total_tokens == 14
    assert resp.model_dump(exclude_unset=True) == OPENAI_RESPONSE


def test_response_requires_at_least_one_choice() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionResponse.model_validate({**OPENAI_RESPONSE, "choices": []})


def test_usage_rejects_negative_tokens() -> None:
    bad = {
        **OPENAI_RESPONSE,
        "usage": {"prompt_tokens": -1, "completion_tokens": 0, "total_tokens": 0},
    }
    with pytest.raises(ValidationError):
        ChatCompletionResponse.model_validate(bad)
