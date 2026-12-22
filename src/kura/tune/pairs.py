"""Labeled prompt pairs: the input to `kura tune`.

A pair is labeled acceptable if an answer to one prompt is an acceptable answer
to the other. Any team can supply its own as JSONL, one object per line:

    {"id": "p1", "a": "How do I reset my password?", "b": "...", "acceptable": true}

QQP's duplicate labels are converted with `from_qqp`. They are a proxy for
acceptability; the hand-checked sample measures how good a proxy.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from kura.datasets.qqp import QQPPair


class PairFormatError(ValueError):
    """The labeled pair file is malformed."""


@dataclass(frozen=True)
class LabeledPair:
    pair_id: str
    a: str
    b: str
    acceptable: bool


_FIELDS = frozenset({"id", "a", "b", "acceptable"})


def load_labeled_pairs(path: Path) -> list[LabeledPair]:
    """Read a JSONL file of labeled pairs. Prompts are kept byte for byte, as the
    gateway sees them. Raises PairFormatError on invalid JSON, wrong fields or
    types, an empty prompt, a duplicate id, or an empty file."""
    pairs: list[LabeledPair] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            where = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PairFormatError(f"{where}: invalid JSON ({exc})") from exc
            if not isinstance(row, dict) or set(row) != _FIELDS:
                raise PairFormatError(f"{where}: fields must be exactly {sorted(_FIELDS)}")
            pair_id, a, b, acceptable = row["id"], row["a"], row["b"], row["acceptable"]
            if not all(isinstance(v, str) for v in (pair_id, a, b)):
                raise PairFormatError(f"{where}: id, a and b must be strings")
            if not isinstance(acceptable, bool):
                raise PairFormatError(f"{where}: acceptable must be true or false")
            if not a or not b:
                raise PairFormatError(f"{where}: prompts must not be empty")
            if pair_id in seen:
                raise PairFormatError(f"{where}: duplicate id {pair_id!r}")
            seen.add(pair_id)
            pairs.append(LabeledPair(pair_id, a, b, acceptable))
    if not pairs:
        raise PairFormatError(f"{path}: no pairs")
    return pairs


def from_qqp(pairs: Iterable[QQPPair]) -> list[LabeledPair]:
    """QQP pairs, with "is duplicate" standing in for "acceptable"."""
    return [LabeledPair(str(p.pair_id), p.question1, p.question2, p.is_duplicate) for p in pairs]
