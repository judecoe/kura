from typing import Any

import pytest

from kura.keys import (
    NO_SYSTEM_PROMPT,
    CacheKey,
    Namespace,
    canonical_json,
    system_prompt_digest,
)

BASE: dict[str, Any] = {
    "model_identity": "local:test-model@sha256:abc",
    "system_prompt_sha256": system_prompt_digest("system", "Be terse."),
    "generation": {"temperature": 0.0, "max_tokens": 64, "stop": ["\n"]},
    "response_format": {"type": "json_object"},
}


def ns(**overrides: Any) -> Namespace:
    return Namespace.build(**{**BASE, **overrides})


def test_canonical_json_is_order_and_whitespace_independent() -> None:
    assert (
        canonical_json({"b": 1, "a": [1, 2]})
        == canonical_json({"a": [1, 2], "b": 1})
        == '{"a":[1,2],"b":1}'
    )


def test_canonical_json_keeps_unicode_and_rejects_nan() -> None:
    assert canonical_json("蔵") == '"蔵"'
    with pytest.raises(ValueError):
        canonical_json(float("nan"))


def test_same_inputs_same_digest() -> None:
    assert ns().digest() == ns().digest()


def test_generation_order_does_not_matter() -> None:
    reordered = {"stop": ["\n"], "max_tokens": 64, "temperature": 0.0}
    assert ns(generation=reordered).digest() == ns().digest()


def test_none_settings_are_dropped() -> None:
    assert ns(generation={**BASE["generation"], "seed": None}).digest() == ns().digest()


@pytest.mark.parametrize(
    "override",
    [
        {"model_identity": "local:test-model@sha256:def"},
        {"system_prompt_sha256": system_prompt_digest("system", "Be verbose.")},
        {"system_prompt_sha256": system_prompt_digest("developer", "Be terse.")},
        {"system_prompt_sha256": NO_SYSTEM_PROMPT},
        {"generation": {"temperature": 0.0, "max_tokens": 65, "stop": ["\n"]}},
        {"generation": {"temperature": 0.0, "max_tokens": 64}},
        {"generation": {**BASE["generation"], "seed": 7}},
        {"response_format": {"type": "text"}},
        {"response_format": None},
    ],
)
def test_any_output_affecting_change_changes_digest(override: dict[str, Any]) -> None:
    assert ns(**override).digest() != ns().digest()


def test_empty_system_prompt_differs_from_none() -> None:
    assert system_prompt_digest("system", "") != NO_SYSTEM_PROMPT


def test_golden_digest() -> None:
    """Fails if the key format changes by accident. If the change is intended,
    bump KEY_VERSION and update this value."""
    assert ns().digest() == GOLDEN_NAMESPACE_DIGEST
    assert CacheKey(ns(), "Hello").exact_digest() == GOLDEN_EXACT_DIGEST


def test_direct_construction_requires_sorted_unique_generation() -> None:
    with pytest.raises(ValueError, match="sorted"):
        Namespace("m", NO_SYSTEM_PROMPT, (("b", "1"), ("a", "1")), "")
    with pytest.raises(ValueError, match="sorted"):
        Namespace("m", NO_SYSTEM_PROMPT, (("a", "1"), ("a", "2")), "")


def test_model_identity_required() -> None:
    with pytest.raises(ValueError, match="model_identity"):
        ns(model_identity="")


def test_exact_digest_is_byte_exact_on_prompt() -> None:
    n = ns()
    digests = {CacheKey(n, p).exact_digest() for p in ("Hello", "hello", "Hello ", " Hello")}
    assert len(digests) == 4


def test_exact_digest_depends_on_namespace() -> None:
    assert (
        CacheKey(ns(), "Hi").exact_digest()
        != CacheKey(ns(response_format=None), "Hi").exact_digest()
    )


GOLDEN_NAMESPACE_DIGEST = "095343b6c8cce8bb3ef47cc21bc1936a4392b9f8856940017ba2ff529b092857"
GOLDEN_EXACT_DIGEST = "3330159a8e8b60874320934887b3ae4671543871b3a75ca63b45ea96931530ee"
