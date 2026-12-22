import json
from pathlib import Path
from typing import Any

import pytest

from kura.datasets.qqp import QQPPair
from kura.tune.pairs import LabeledPair, PairFormatError, from_qqp, load_labeled_pairs


def write(tmp_path: Path, *rows: Any) -> Path:
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return path


def row(pair_id: str = "p1", **overrides: Any) -> dict[str, Any]:
    return {"id": pair_id, "a": "How?", "b": "In what way?", "acceptable": True} | overrides


def test_loads_pairs_and_keeps_prompts_byte_for_byte(tmp_path: Path) -> None:
    path = write(tmp_path, row(a="  Spaced  ", b="日本?"), row("p2", acceptable=False))
    assert load_labeled_pairs(path) == [
        LabeledPair("p1", "  Spaced  ", "日本?", True),
        LabeledPair("p2", "How?", "In what way?", False),
    ]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("not json", "invalid JSON"),
        ({"id": "p1", "a": "x", "b": "y"}, "fields must be"),
        (row(id=1), "must be strings"),
        (row(acceptable=1), "true or false"),
        (row(b=""), "must not be empty"),
    ],
)
def test_rejects_malformed_rows(tmp_path: Path, bad: Any, message: str) -> None:
    with pytest.raises(PairFormatError, match=message):
        load_labeled_pairs(write(tmp_path, bad))


def test_rejects_duplicate_ids_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(PairFormatError, match="duplicate id"):
        load_labeled_pairs(write(tmp_path, row(), row()))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(PairFormatError, match="no pairs"):
        load_labeled_pairs(empty)


def test_qqp_duplicates_become_acceptable() -> None:
    pairs = [QQPPair(7, 1, 2, "a?", "b?", True), QQPPair(8, 3, 4, "c?", "d?", False)]
    assert from_qqp(pairs) == [
        LabeledPair("7", "a?", "b?", True),
        LabeledPair("8", "c?", "d?", False),
    ]
