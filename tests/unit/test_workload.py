import random
from collections import Counter
from dataclasses import replace

import pytest

from kura.tune.pairs import LabeledPair
from kura.workload import LEVELS, Intent, Query, build_catalog, describe, generate


def pair(pair_id: str, a: str, b: str, acceptable: bool = True) -> LabeledPair:
    return LabeledPair(pair_id, a, b, acceptable=acceptable)


CATALOG = [Intent(str(i), f"question {i}", f"reworded {i}") for i in range(500)]


def stream(
    *, exponent: float = 0.9, paraphrase_share: float = 0.3, seed: int = 1, requests: int = 5000
) -> list[Query]:
    return generate(
        CATALOG,
        requests=requests,
        exponent=exponent,
        paraphrase_share=paraphrase_share,
        seed=seed,
    )


def test_catalog_takes_one_duplicate_pair_per_linked_group() -> None:
    pairs = [
        pair("1", "a", "b", acceptable=False),
        pair("2", "b", "c"),
        pair("3", "c", "d"),  # linked to 2, so not a second intent
        pair("4", "x", "y"),
        pair("5", "m", "n", acceptable=False),  # no duplicate, no intent
    ]
    catalog = build_catalog(pairs, size=2, seed=1)
    assert {i.pair_id for i in catalog} == {"2", "4"}
    assert Intent("2", "b", "c") in catalog


def test_catalog_does_not_depend_on_input_order() -> None:
    pairs = [pair(f"{i:03}", f"q{i}", f"r{i}") for i in range(100)]
    shuffled = random.Random(4).sample(pairs, len(pairs))
    first = build_catalog(pairs, size=50, seed=7)
    assert first == build_catalog(shuffled, size=50, seed=7)
    assert first != build_catalog(pairs, size=50, seed=8)


@pytest.mark.parametrize("size", [0, 3])
def test_catalog_refuses_a_size_it_cannot_fill(size: int) -> None:
    with pytest.raises(ValueError, match="size must be 1 to 2"):
        build_catalog([pair("1", "a", "b"), pair("2", "c", "d")], size=size, seed=1)


def test_same_seed_same_stream() -> None:
    assert stream(seed=3) == stream(seed=3)
    assert stream(seed=3) != stream(seed=4)


def test_every_query_uses_its_own_intents_wording() -> None:
    by_id = {i.pair_id: i for i in CATALOG}
    for q in stream():
        intent = by_id[q.pair_id]
        assert q.prompt == (intent.paraphrase if q.paraphrased else intent.prompt)


def test_popularity_follows_the_zipf_weights() -> None:
    n = 100_000
    counts = Counter(q.pair_id for q in stream(exponent=1.0, requests=n))
    total = sum(1 / r for r in range(1, len(CATALOG) + 1))
    for rank in (1, 2, 10):
        expected = n / rank / total
        assert counts[str(rank - 1)] == pytest.approx(expected, rel=0.1)


def test_paraphrase_share() -> None:
    share = sum(q.paraphrased for q in stream(paraphrase_share=0.3)) / 5000
    assert share == pytest.approx(0.3, abs=0.03)
    assert not any(q.paraphrased for q in stream(paraphrase_share=0.0))
    assert all(q.paraphrased for q in stream(paraphrase_share=1.0))


def test_levels_go_from_less_to_more_repetition() -> None:
    shares = [describe(stream(exponent=e)).exact_repeat_share for e in LEVELS.values()]
    assert list(LEVELS) == ["low", "medium", "high"]
    assert shares == sorted(shares)
    assert len(set(shares)) == 3


def test_describe_counts_repeats() -> None:
    a, a2, b = Query("1", False, "a"), Query("1", True, "a2"), Query("2", False, "b")
    stats = describe([a, a2, a, b])
    assert (stats.requests, stats.distinct_intents, stats.distinct_prompts) == (4, 2, 3)
    assert stats.exact_repeat_share == 0.25  # the second "a"
    assert stats.intent_repeat_share == 0.5  # that one and "a2"


def test_fingerprint_depends_on_prompts_order_and_boundaries() -> None:
    a, b = Query("1", False, "ab"), Query("2", False, "c")
    moved = [replace(a, prompt="a"), replace(b, prompt="bc")]
    hashes = {describe(s).sha256 for s in ([a, b], [b, a], moved)}
    assert len(hashes) == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"requests": 0}, "requests"),
        ({"exponent": -0.1}, "exponent"),
        ({"paraphrase_share": 1.1}, "paraphrase_share"),
    ],
)
def test_generate_rejects_bad_settings(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stream(**kwargs)  # type: ignore[arg-type]


def test_empty_inputs_are_errors() -> None:
    with pytest.raises(ValueError, match="catalog"):
        generate([], requests=1, exponent=1, paraphrase_share=0, seed=1)
    with pytest.raises(ValueError, match="stream"):
        describe([])
