import hashlib
import zipfile
from pathlib import Path

import pytest

from kura.datasets.qqp import (
    QQPFormatError,
    QQPPair,
    component_sizes,
    parse_lines,
    read_labeled_pairs,
    sample_questions,
    summarize,
    verify_checksum,
)

HEADER = "id\tqid1\tqid2\tquestion1\tquestion2\tis_duplicate\n"
ROWS = [
    '1\t10\t11\tHow do I "enable" dark mode?\tHow can I turn on dark mode?\t1\n',
    "2\t10\t12\tHow do I enable dark mode?\tHow do I disable dark mode?\t0\n",
    "3\t13\t14\tWhat is Python 3.12?\tWhat is Python 3.13?\t0\n",
    "4\t15\t16\tWhy is the sky blue?\tWhy is the sky blue?\t1\n",
]


def _pair(pid: int, a: int, b: int, dup: bool = False, q1: str = "a", q2: str = "b") -> QQPPair:
    return QQPPair(pid, a, b, q1, q2, dup)


def test_parse_lines_keeps_literal_quotes() -> None:
    pairs = list(parse_lines([HEADER, *ROWS]))
    assert len(pairs) == 4
    assert pairs[0] == QQPPair(
        1, 10, 11, 'How do I "enable" dark mode?', "How can I turn on dark mode?", True
    )
    assert pairs[1].is_duplicate is False


def test_parse_lines_rejects_bad_header() -> None:
    with pytest.raises(QQPFormatError, match="header"):
        list(parse_lines(["id\tquestion1\tquestion2\n"]))


def test_parse_lines_rejects_empty_input() -> None:
    with pytest.raises(QQPFormatError, match="header"):
        list(parse_lines([]))


def test_parse_lines_rejects_wrong_field_count_with_line_number() -> None:
    with pytest.raises(QQPFormatError, match=r":3: expected 6 fields, got 5"):
        list(parse_lines([HEADER, ROWS[0], "2\t10\t12\tq1\t0\n"], source="f"))


@pytest.mark.parametrize("label", ["2", "", "yes"])
def test_parse_lines_rejects_bad_label(label: str) -> None:
    with pytest.raises(QQPFormatError, match="bad label"):
        list(parse_lines([HEADER, f"1\t2\t3\ta\tb\t{label}\n"]))


def test_parse_lines_rejects_non_integer_id() -> None:
    with pytest.raises(QQPFormatError, match="non-integer"):
        list(parse_lines([HEADER, "x\t2\t3\ta\tb\t0\n"]))


def _write_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("QQP/train.tsv", HEADER + "".join(ROWS[:3]))
        z.writestr("QQP/dev.tsv", HEADER + ROWS[3])
        z.writestr("QQP/test.tsv", "id\tquestion1\tquestion2\n0\tx\ty\n")


def test_read_labeled_pairs_reads_train_and_dev_only(tmp_path: Path) -> None:
    zip_path = tmp_path / "qqp.zip"
    _write_zip(zip_path)
    pairs = read_labeled_pairs(zip_path)
    assert [p.pair_id for p in pairs] == [1, 2, 3, 4]


def test_read_labeled_pairs_keeps_carriage_return_inside_a_row(tmp_path: Path) -> None:
    zip_path = tmp_path / "qqp.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("QQP/train.tsv", HEADER + "1\t2\t3\ta\rb\tc\t0\n")
        z.writestr("QQP/dev.tsv", HEADER)
    [pair] = read_labeled_pairs(zip_path)
    assert pair.question1 == "a\rb"


def test_verify_checksum(tmp_path: Path) -> None:
    f = tmp_path / "blob"
    f.write_bytes(b"kura")
    verify_checksum(f, hashlib.sha256(b"kura").hexdigest())
    with pytest.raises(QQPFormatError, match="sha256"):
        verify_checksum(f, "0" * 64)


def test_component_sizes_groups_pairs_sharing_questions() -> None:
    pairs = [
        _pair(1, 1, 2),
        _pair(2, 2, 3),
        _pair(3, 3, 1),
        _pair(4, 4, 5),
        _pair(5, 6, 7),
        _pair(6, 7, 8),
    ]
    assert component_sizes(pairs) == [3, 2, 1]


def test_summarize_counts() -> None:
    s = summarize(list(parse_lines([HEADER, *ROWS])))
    assert s["pairs"] == 4
    assert s["duplicates"] == 2
    assert s["duplicate_rate"] == 0.5
    assert s["distinct_qids"] == 7
    assert s["identical_text_pairs"] == 1
    assert s["identical_text_duplicate_rate"] == 1.0
    assert s["questions_in_more_than_one_pair"] == 1  # qid 10
    assert s["components"] == 3
    assert s["number_mismatch_pairs"] == 1  # 3.12 vs 3.13
    assert s["number_mismatch_duplicate_rate"] == 0.0
    assert s["negation_mismatch_pairs"] == 0  # "disable" is not lexical negation


def test_summarize_detects_negation_mismatch_and_label_conflicts() -> None:
    pairs = [
        _pair(1, 1, 2, False, "Is it safe?", "Isn't it safe?"),
        _pair(2, 2, 1, True, "Isn't it safe?", "Is it safe?"),
    ]
    s = summarize(pairs)
    assert s["negation_mismatch_pairs"] == 2
    assert s["repeated_qid_pairs"] == 1
    assert s["qid_pairs_with_conflicting_labels"] == 1


def test_summarize_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize([])


def test_sample_questions_is_reproducible_and_distinct() -> None:
    pairs = list(parse_lines([HEADER, *ROWS]))
    a = sample_questions(pairs, 4, seed=1)
    assert a == sample_questions(list(reversed(pairs)), 4, seed=1)
    assert len(set(a)) == 4


def test_sample_questions_rejects_oversized_request() -> None:
    pairs = list(parse_lines([HEADER, *ROWS]))
    with pytest.raises(ValueError, match="distinct"):
        sample_questions(pairs, 100, seed=1)
