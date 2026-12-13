"""Validates the near-miss pair file itself.

The test that these pairs never hit the cache at the shipped threshold arrives
with the semantic cache (week 2) and is never loosened.
"""

from collections import Counter
from pathlib import Path

import pytest

from kura.datasets.adversarial import (
    NearMissCategory,
    NearMissFormatError,
    load_near_miss_pairs,
)

NEAR_MISS_FILE = Path(__file__).parent / "near_miss.jsonl"
MIN_PER_CATEGORY = 6


def test_file_loads_and_has_a_few_dozen_pairs() -> None:
    pairs = load_near_miss_pairs(NEAR_MISS_FILE)
    assert len(pairs) >= 36


def test_every_category_is_covered() -> None:
    counts = Counter(p.category for p in load_near_miss_pairs(NEAR_MISS_FILE))
    for category in NearMissCategory:
        assert counts[category] >= MIN_PER_CATEGORY, category


def test_ids_are_prefixed_by_category() -> None:
    prefix = {
        NearMissCategory.NEGATION: "neg-",
        NearMissCategory.OPPOSITE_ACTION: "opp-",
        NearMissCategory.NUMBER_OR_VERSION: "num-",
        NearMissCategory.SWAPPED_COMPARISON: "swp-",
        NearMissCategory.ENTITY_SWAP: "ent-",
        NearMissCategory.UNIT_OR_SCOPE: "unt-",
    }
    for p in load_near_miss_pairs(NEAR_MISS_FILE):
        assert p.pair_id.startswith(prefix[p.category]), p.pair_id


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "invalid JSON"),
        ('{"id": "x", "category": "negation", "a": "q"}', "fields must be"),
        ('{"id": "x", "category": "negation", "a": "q", "b": 1}', "must be strings"),
        ('{"id": "x", "category": "vibes", "a": "q", "b": "r"}', "unknown category"),
        ('{"id": "x", "category": "negation", "a": " q", "b": "r"}', "trimmed"),
        ('{"id": "x", "category": "negation", "a": "", "b": "r"}', "non-blank"),
        ('{"id": "x", "category": "negation", "a": "q", "b": "q"}', "identical"),
    ],
)
def test_rejects_malformed_rows(tmp_path: Path, line: str, message: str) -> None:
    f = tmp_path / "pairs.jsonl"
    f.write_text(line + "\n")
    with pytest.raises(NearMissFormatError, match=message):
        load_near_miss_pairs(f)


def test_rejects_duplicate_id_and_duplicate_pair(tmp_path: Path) -> None:
    row = '{{"id": "{id}", "category": "negation", "a": "{a}", "b": "{b}"}}\n'
    f = tmp_path / "pairs.jsonl"
    f.write_text(row.format(id="x", a="q", b="r") + row.format(id="x", a="s", b="t"))
    with pytest.raises(NearMissFormatError, match="duplicate id"):
        load_near_miss_pairs(f)
    f.write_text(row.format(id="x", a="q", b="r") + row.format(id="y", a="r", b="q"))
    with pytest.raises(NearMissFormatError, match="duplicate pair"):
        load_near_miss_pairs(f)
