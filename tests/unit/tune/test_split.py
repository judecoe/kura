import random

import pytest

from kura.tune.pairs import LabeledPair
from kura.tune.split import components, normalize, split_pairs


def pair(pair_id: str, a: str, b: str) -> LabeledPair:
    return LabeledPair(pair_id, a, b, acceptable=True)


def many(n: int) -> list[LabeledPair]:
    """n pairs in chains of 1 to 4, a rough stand-in for QQP's structure."""
    rng, i = random.Random(3), 0
    out: list[LabeledPair] = []
    while len(out) < n:
        length = rng.randint(1, 4)
        out += [pair(f"p{len(out) + j:05}", f"q{i + j}", f"q{i + j + 1}") for j in range(length)]
        i += length + 1
    return out[:n]


def test_normalize_folds_case_and_whitespace_only() -> None:
    assert normalize("  How  do I\tfix\nIT? ") == "how do i fix it?"
    assert normalize("résumé") != normalize("resume")


def test_pairs_sharing_a_prompt_stay_together() -> None:
    pairs = [
        pair("1", "a", "b"),
        pair("2", "b", "c"),  # chained to 1 through b
        pair("3", "C", "d"),  # and to 2 through c, ignoring case
        pair("4", "x", "y"),
    ]
    groups = components(pairs)
    assert [[p.pair_id for p in g] for g in groups] == [["1", "2", "3"], ["4"]]


def test_no_prompt_is_on_both_sides() -> None:
    split = split_pairs(many(2000), seed=1)
    tuning = {normalize(t) for p in split.tuning for t in (p.a, p.b)}
    held_out = {normalize(t) for p in split.held_out for t in (p.a, p.b)}
    assert not tuning & held_out
    assert len(split.tuning) + len(split.held_out) == 2000


def test_sides_are_close_to_the_requested_share() -> None:
    split = split_pairs(many(2000), seed=1)
    assert 990 <= len(split.tuning) <= 1010
    assert len(split_pairs(many(2000), seed=1, tuning_share=0.8).tuning) >= 1600


def test_same_seed_same_split_whatever_the_input_order() -> None:
    pairs = many(500)
    shuffled = random.Random(9).sample(pairs, len(pairs))
    first, again = split_pairs(pairs, seed=5), split_pairs(shuffled, seed=5)
    assert {p.pair_id for p in first.tuning} == {p.pair_id for p in again.tuning}
    other = split_pairs(pairs, seed=6)
    assert {p.pair_id for p in first.tuning} != {p.pair_id for p in other.tuning}


def test_refuses_what_it_cannot_split() -> None:
    with pytest.raises(ValueError, match="too few"):
        split_pairs([pair("1", "a", "b")], seed=1)
    with pytest.raises(ValueError, match="tuning_share"):
        split_pairs(many(10), seed=1, tuning_share=1.0)
