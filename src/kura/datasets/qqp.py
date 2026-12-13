"""Quora Question Pairs (QQP), as distributed in the GLUE benchmark.

The original Quora URL (qim.fb.com) no longer resolves, so we use the GLUE copy.
Only train.tsv and dev.tsv carry labels; test.tsv is unlabeled and unused.

Rows are tab-separated with exactly six fields. Question text contains literal
double quotes, so we split on tabs instead of using csv quoting rules, and reject
any row whose field count is wrong instead of guessing.
"""

from __future__ import annotations

import hashlib
import io
import random
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kura.stats import percentile

QQP_URL = "https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip"
QQP_SHA256 = "40e7c862c04eb26ee04b67fd900e76c45c6ba8e6d8fab4f8f1f8072a1a3fbae0"
LABELED_MEMBERS = ("QQP/train.tsv", "QQP/dev.tsv")

_HEADER = ("id", "qid1", "qid2", "question1", "question2", "is_duplicate")


class QQPFormatError(ValueError):
    """A QQP file did not have the expected shape."""


@dataclass(frozen=True)
class QQPPair:
    """One labeled question pair."""

    pair_id: int
    qid1: int
    qid2: int
    question1: str
    question2: str
    is_duplicate: bool


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str = QQP_SHA256) -> None:
    """Raise QQPFormatError if the file's sha256 does not match."""
    actual = sha256_file(path)
    if actual != expected:
        raise QQPFormatError(f"{path}: sha256 {actual} != expected {expected}")


def parse_lines(lines: Iterable[str], source: str = "<lines>") -> Iterator[QQPPair]:
    """Parse labeled QQP TSV lines (header first) into pairs.

    Raises QQPFormatError on a bad header, wrong field count, or a label
    other than 0 or 1. Line numbers in errors are 1-based and include the header.
    """
    it = iter(lines)
    header = next(it, None)
    if header is None or tuple(header.rstrip("\r\n").split("\t")) != _HEADER:
        raise QQPFormatError(f"{source}: unexpected header {header!r}")
    for lineno, raw in enumerate(it, start=2):
        fields = raw.rstrip("\r\n").split("\t")
        if len(fields) != len(_HEADER):
            raise QQPFormatError(f"{source}:{lineno}: expected 6 fields, got {len(fields)}")
        pair_id, qid1, qid2, q1, q2, label = fields
        if label not in ("0", "1"):
            raise QQPFormatError(f"{source}:{lineno}: bad label {label!r}")
        try:
            yield QQPPair(int(pair_id), int(qid1), int(qid2), q1, q2, label == "1")
        except ValueError as exc:
            raise QQPFormatError(f"{source}:{lineno}: non-integer id ({exc})") from exc


def read_labeled_pairs(zip_path: Path) -> list[QQPPair]:
    """Read every labeled pair (train + dev) straight from the GLUE zip.

    Members are opened in place, never extracted, so archive paths are never
    written to disk.
    """
    pairs: list[QQPPair] = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in LABELED_MEMBERS:
            with archive.open(member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
                pairs.extend(parse_lines(text, source=member))
    return pairs


def component_sizes(pairs: Iterable[QQPPair]) -> list[int]:
    """Sizes (in pairs) of connected components of the question graph, largest first.

    Questions are nodes and pairs are edges. A random pair-level split puts the
    same question on both sides of a tune/held-out split; splitting by
    component does not. This measures how much that matters.
    """
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    edges = [(p.qid1, p.qid2) for p in pairs]
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    sizes = Counter(find(a) for a, _ in edges)
    return sorted(sizes.values(), reverse=True)


_DIGITS = re.compile(r"\d+")
_NEGATION = re.compile(r"\b(not|no|never|without)\b|n't\b", re.IGNORECASE)


def _numbers(text: str) -> frozenset[str]:
    return frozenset(_DIGITS.findall(text))


def _has_negation(text: str) -> bool:
    return _NEGATION.search(text) is not None


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _length_summary(values: Sequence[float]) -> dict[str, float]:
    return {f"p{p}": percentile(values, p) for p in (5, 50, 95, 99)} | {"max": max(values)}


def summarize(pairs: Sequence[QQPPair]) -> dict[str, Any]:
    """Descriptive statistics used to judge QQP as a proxy for cache correctness.

    Includes two crude near-miss heuristics (differing numbers, negation on one
    side only) to show whether QQP contains the false-hit categories the design
    cares about, and how they are labeled. They are heuristics, not ground truth.
    """
    if not pairs:
        raise ValueError("summarize needs at least one pair")
    n = len(pairs)
    n_dup = sum(p.is_duplicate for p in pairs)

    texts_by_qid: dict[int, set[str]] = {}
    for p in pairs:
        texts_by_qid.setdefault(p.qid1, set()).add(p.question1)
        texts_by_qid.setdefault(p.qid2, set()).add(p.question2)
    appearances = Counter[int]()
    for p in pairs:
        appearances[p.qid1] += 1
        appearances[p.qid2] += 1

    unordered = Counter(frozenset((p.qid1, p.qid2)) for p in pairs)
    labels_by_edge: dict[frozenset[int], set[bool]] = {}
    for p in pairs:
        labels_by_edge.setdefault(frozenset((p.qid1, p.qid2)), set()).add(p.is_duplicate)

    identical = [p for p in pairs if p.question1 == p.question2]
    identical_ci = [p for p in pairs if p.question1.strip().lower() == p.question2.strip().lower()]
    empty = sum(1 for p in pairs if not p.question1.strip() or not p.question2.strip())

    number_mismatch = [
        p
        for p in pairs
        if _numbers(p.question1)
        and _numbers(p.question2)
        and _numbers(p.question1) != _numbers(p.question2)
    ]
    negation_mismatch = [
        p for p in pairs if _has_negation(p.question1) != _has_negation(p.question2)
    ]

    questions = [q for p in pairs for q in (p.question1, p.question2)]
    sizes = component_sizes(pairs)

    return {
        "pairs": n,
        "duplicates": n_dup,
        "duplicate_rate": n_dup / n,
        "distinct_qids": len(texts_by_qid),
        "qids_with_multiple_texts": sum(1 for t in texts_by_qid.values() if len(t) > 1),
        "distinct_question_texts": len(set(questions)),
        "pairs_with_empty_question": empty,
        "identical_text_pairs": len(identical),
        "identical_text_duplicate_rate": _rate(
            sum(p.is_duplicate for p in identical), len(identical)
        ),
        "identical_ignoring_case_pairs": len(identical_ci),
        "repeated_qid_pairs": sum(c - 1 for c in unordered.values() if c > 1),
        "qid_pairs_with_conflicting_labels": sum(1 for s in labels_by_edge.values() if len(s) > 1),
        "question_chars": _length_summary([len(q) for q in questions]),
        "question_words": _length_summary([len(q.split()) for q in questions]),
        "questions_in_more_than_one_pair": sum(1 for c in appearances.values() if c > 1),
        "max_pairs_per_question": max(appearances.values()),
        "components": len(sizes),
        "largest_component_pairs": sizes[0],
        "share_of_pairs_in_largest_component": sizes[0] / n,
        "share_of_pairs_in_singleton_components": sum(1 for s in sizes if s == 1) / n,
        "number_mismatch_pairs": len(number_mismatch),
        "number_mismatch_duplicate_rate": _rate(
            sum(p.is_duplicate for p in number_mismatch), len(number_mismatch)
        ),
        "negation_mismatch_pairs": len(negation_mismatch),
        "negation_mismatch_duplicate_rate": _rate(
            sum(p.is_duplicate for p in negation_mismatch), len(negation_mismatch)
        ),
    }


def sample_questions(pairs: Sequence[QQPPair], n: int, seed: int) -> list[str]:
    """n distinct question texts, sampled reproducibly.

    Texts are deduplicated and sorted before sampling, so the result depends
    only on the data, n and seed, not on file order.
    """
    texts = sorted({q for p in pairs for q in (p.question1, p.question2)})
    if n > len(texts):
        raise ValueError(f"asked for {n} questions, only {len(texts)} distinct")
    return random.Random(seed).sample(texts, n)
