from typing import Any

import pytest

from kura.boundary import (
    GATED_FIELDS,
    GENERATION_FIELDS,
    STRUCTURAL_FIELDS,
    Bypass,
    BypassReason,
    Cacheable,
    classify,
)
from kura.keys import NO_SYSTEM_PROMPT, system_prompt_digest
from kura.schemas import ChatCompletionRequest

MODEL_ID = "local:test@1"
SYS = {"role": "system", "content": "Be terse."}
USER = {"role": "user", "content": "What is a mutex?"}


def req(**overrides: Any) -> ChatCompletionRequest:
    body: dict[str, Any] = {"model": "m", "messages": [SYS, USER], "temperature": 0}
    body.update(overrides)
    return ChatCompletionRequest.model_validate(body)


def cacheable(r: ChatCompletionRequest) -> Cacheable:
    result = classify(r, MODEL_ID)
    assert isinstance(result, Cacheable), result
    return result


# ---------------------------------------------------------------- cacheable


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"messages": [USER]},
        {"messages": [{"role": "developer", "content": "Be terse."}, USER]},
        {"messages": [SYS, {"role": "user", "content": [{"type": "text", "text": "Hi"}]}]},
        {"temperature": 0.0},
        {"n": 1},
        {"stream": False},
        {"logprobs": False},
        {"user": "end-user-7"},
        {"max_tokens": 10, "seed": 3, "stop": "\n", "top_p": 1.0},
        {"response_format": {"type": "json_object"}},
    ],
)
def test_cacheable(overrides: dict[str, Any]) -> None:
    cacheable(req(**overrides))


def test_key_holds_user_text_and_namespace_fields() -> None:
    key = cacheable(req(max_tokens=10, response_format={"type": "json_object"})).key
    assert key.prompt == "What is a mutex?"
    ns = key.namespace
    assert ns.model_identity == MODEL_ID
    assert ns.system_prompt_sha256 == system_prompt_digest("system", "Be terse.")
    assert dict(ns.generation) == {"max_tokens": "10", "temperature": "0.0"}
    assert ns.response_format == '{"type":"json_object"}'


def test_no_system_prompt_uses_sentinel() -> None:
    assert cacheable(req(messages=[USER])).key.namespace.system_prompt_sha256 == NO_SYSTEM_PROMPT


def test_text_part_and_plain_string_share_a_key() -> None:
    plain = cacheable(req(messages=[USER])).key
    parts = cacheable(
        req(messages=[{"role": "user", "content": [{"type": "text", "text": USER["content"]}]}])
    ).key
    assert plain == parts


def test_fields_that_do_not_change_output_do_not_change_the_key() -> None:
    base = cacheable(req()).key
    for overrides in ({"user": "x"}, {"n": 1}, {"stream": False}, {"logprobs": False}):
        assert cacheable(req(**overrides)).key == base, overrides


def test_system_and_developer_roles_get_different_namespaces() -> None:
    system = cacheable(req()).key.namespace
    developer = cacheable(
        req(messages=[{"role": "developer", "content": "Be terse."}, USER])
    ).key.namespace
    assert system != developer


def test_different_model_identity_different_namespace() -> None:
    a = classify(req(), "local:a@1")
    b = classify(req(), "local:b@1")
    assert isinstance(a, Cacheable) and isinstance(b, Cacheable)
    assert a.key.namespace != b.key.namespace


# ---------------------------------------------------------------- bypass

TOOL = {"type": "function", "function": {"name": "f", "parameters": {}}}
ASSISTANT = {"role": "assistant", "content": "Earlier answer."}


@pytest.mark.parametrize(
    ("overrides", "reason", "detail"),
    [
        ({"logit_bias": {"1": 5}}, BypassReason.UNRECOGNIZED_FIELD, "logit_bias"),
        ({"functions": [TOOL["function"]]}, BypassReason.UNRECOGNIZED_FIELD, "functions"),
        (
            {"messages": [SYS, {**USER, "name": "bob"}]},
            BypassReason.UNRECOGNIZED_FIELD,
            "messages[1].name",
        ),
        ({"stream": True}, BypassReason.STREAMING, ""),
        ({"temperature": None}, BypassReason.TEMPERATURE_NOT_ZERO, "unset"),
        ({"temperature": 0.7}, BypassReason.TEMPERATURE_NOT_ZERO, "0.7"),
        ({"temperature": 1e-9}, BypassReason.TEMPERATURE_NOT_ZERO, "1e-09"),
        ({"n": 2}, BypassReason.MULTIPLE_CHOICES, "2"),
        ({"tools": [TOOL]}, BypassReason.TOOLS, ""),
        ({"tools": []}, BypassReason.TOOLS, ""),
        ({"tool_choice": "none"}, BypassReason.TOOLS, ""),
        ({"logprobs": True}, BypassReason.LOGPROBS, ""),
        ({"messages": [SYS]}, BypassReason.NO_USER_MESSAGE, ""),
        ({"messages": [ASSISTANT]}, BypassReason.NO_USER_MESSAGE, ""),
        (
            {"messages": [SYS, USER, ASSISTANT, USER]},
            BypassReason.MULTI_TURN,
            "system,user,assistant,user",
        ),
        ({"messages": [USER, USER]}, BypassReason.MULTI_TURN, "user,user"),
        ({"messages": [SYS, SYS, USER]}, BypassReason.MULTI_TURN, "system,system,user"),
        ({"messages": [USER, SYS]}, BypassReason.MULTI_TURN, "user,system"),
        ({"messages": [ASSISTANT, USER]}, BypassReason.MULTI_TURN, "assistant,user"),
        (
            {"messages": [SYS, {"role": "tool", "content": "42"}, USER]},
            BypassReason.MULTI_TURN,
            "system,tool,user",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
                ]
            },
            BypassReason.NON_TEXT_CONTENT,
            "image_url",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                    }
                ]
            },
            BypassReason.MULTI_PART_CONTENT,
            "2 text parts",
        ),
        (
            {"messages": [{"role": "user", "content": []}]},
            BypassReason.MULTI_PART_CONTENT,
            "0 text parts",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "a", "cache_control": {}}],
                    }
                ]
            },
            BypassReason.NON_TEXT_CONTENT,
            "malformed text part",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
            BypassReason.NON_TEXT_CONTENT,
            "malformed text part",
        ),
        (
            {"messages": [{"role": "user", "content": None}]},
            BypassReason.NON_TEXT_CONTENT,
            "user content is null",
        ),
        (
            {"messages": [{"role": "system", "content": [{"type": "image_url"}]}, USER]},
            BypassReason.NON_TEXT_CONTENT,
            "image_url",
        ),
    ],
)
def test_bypass(overrides: dict[str, Any], reason: BypassReason, detail: str) -> None:
    assert classify(req(**overrides), MODEL_ID) == Bypass(reason, detail)


def test_first_failing_check_wins() -> None:
    result = classify(req(stream=True, temperature=1.0, logit_bias={}), MODEL_ID)
    assert result == Bypass(BypassReason.UNRECOGNIZED_FIELD, "logit_bias")
    assert classify(req(stream=True, temperature=1.0), MODEL_ID) == Bypass(BypassReason.STREAMING)


def test_every_schema_field_has_a_cacheability_decision() -> None:
    """Adding a field to ChatCompletionRequest must come with a decision: does it
    go in the namespace, gate cacheability, or not affect output?"""
    decided = set(GENERATION_FIELDS) | GATED_FIELDS | STRUCTURAL_FIELDS
    assert set(ChatCompletionRequest.model_fields) == decided
    assert len(decided) == len(GENERATION_FIELDS) + len(GATED_FIELDS) + len(STRUCTURAL_FIELDS)
