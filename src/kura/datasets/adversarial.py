"""Hand-built near-miss pairs: prompts that read alike but need different answers.

Every pair must NOT produce a semantic hit at the shipped threshold. The file is
JSONL, one object per line: {"id", "category", "a", "b"}.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class NearMissCategory(StrEnum):
    """Kinds of near miss, matching design question 3."""

    NEGATION = "negation"
    OPPOSITE_ACTION = "opposite_action"  # enable/disable, install/uninstall, buy/sell
    NUMBER_OR_VERSION = "number_or_version"
    SWAPPED_COMPARISON = "swapped_comparison"  # A vs B reversed, from/to reversed
    ENTITY_SWAP = "entity_swap"  # same question about a different thing
    UNIT_OR_SCOPE = "unit_or_scope"  # local vs remote, per hour vs per year


class NearMissFormatError(ValueError):
    """The near-miss file is malformed."""


@dataclass(frozen=True)
class NearMissPair:
    """Two prompts whose answers are not interchangeable."""

    pair_id: str
    category: NearMissCategory
    a: str
    b: str


_FIELDS = frozenset({"id", "category", "a", "b"})


def load_near_miss_pairs(path: Path) -> list[NearMissPair]:
    """Load and validate the near-miss file.

    Raises NearMissFormatError for: invalid JSON, wrong fields, unknown
    category, blank or untrimmed text, a == b, duplicate ids, or the same
    unordered pair listed twice.
    """
    pairs: list[NearMissPair] = []
    seen_ids: set[str] = set()
    seen_pairs: set[frozenset[str]] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"{path}:{lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NearMissFormatError(f"{where}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict) or set(row) != _FIELDS:
            raise NearMissFormatError(f"{where}: fields must be exactly {sorted(_FIELDS)}")
        if not all(isinstance(row[k], str) for k in _FIELDS):
            raise NearMissFormatError(f"{where}: all fields must be strings")
        try:
            category = NearMissCategory(row["category"])
        except ValueError as exc:
            raise NearMissFormatError(f"{where}: unknown category {row['category']!r}") from exc
        a, b, pair_id = row["a"], row["b"], row["id"]
        for text in (a, b):
            if not text.strip() or text != text.strip():
                raise NearMissFormatError(f"{where}: text must be non-blank and trimmed")
        if a == b:
            raise NearMissFormatError(f"{where}: a and b are identical")
        if pair_id in seen_ids:
            raise NearMissFormatError(f"{where}: duplicate id {pair_id!r}")
        key = frozenset((a, b))
        if key in seen_pairs:
            raise NearMissFormatError(f"{where}: duplicate pair")
        seen_ids.add(pair_id)
        seen_pairs.add(key)
        pairs.append(NearMissPair(pair_id, category, a, b))
    return pairs
