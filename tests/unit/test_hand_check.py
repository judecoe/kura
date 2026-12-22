import json
from collections import Counter
from pathlib import Path

import pytest

from kura.hand_check import (
    BANDS,
    SampledPair,
    draw_sample,
    label,
    presentation_order,
    read_labels,
    read_sample,
    report_markdown,
    tally,
    write_sample,
)
from kura.stats import clopper_pearson


def rows() -> list[dict[str, object]]:
    """Twenty tuning pairs per band and label, plus ones that must never be drawn."""
    out: list[dict[str, object]] = []
    scores = {b.name: (b.low if b.low > 0 else 0.5) + 0.001 for b in BANDS}
    for band in BANDS:
        for duplicate in (False, True):
            for i in range(20):
                out.append(
                    {"id": f"{band.name}-{duplicate}-{i}", "set": "tuning",
                     "acceptable": duplicate, "score": scores[band.name]}
                )  # fmt: skip
    out.append({"id": "held", "set": "held_out", "acceptable": False, "score": 0.995})
    out.append({"id": "unreadable", "set": "tuning", "acceptable": False, "score": None})
    return out


def test_draws_the_planned_number_from_each_cell() -> None:
    sample = draw_sample(rows())
    counts = Counter((p.band, p.qqp_duplicate) for p in sample)
    for band in BANDS:
        assert counts[(band.name, False)] == band.not_duplicate
        assert counts[(band.name, True)] == band.duplicate
    assert len(sample) == len({p.id for p in sample}) == 100
    assert not {"held", "unreadable"} & {p.id for p in sample}


def test_a_perfect_score_falls_in_the_top_band() -> None:
    data = [r for r in rows() if r["id"] != "0.99-1.00-True-0"]
    data.append({"id": "perfect", "set": "tuning", "acceptable": True, "score": 1.0})
    data += [{"id": f"x{i}", "set": "tuning", "acceptable": True, "score": 1.0} for i in range(30)]
    top = [p for p in draw_sample(data) if p.band == "0.99-1.00" and p.qqp_duplicate]
    assert len(top) == 10


def test_same_seed_same_sample_whatever_the_order() -> None:
    data = rows()
    assert draw_sample(data) == draw_sample(data[::-1])
    assert draw_sample(data, seed=1) != draw_sample(data)


def test_too_few_pairs_in_a_cell_is_an_error() -> None:
    with pytest.raises(ValueError, match="only"):
        draw_sample(rows()[:10])


def test_sample_file_round_trips_and_is_never_replaced(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    sample = draw_sample(rows())
    write_sample(path, sample)
    assert read_sample(path) == sample
    with pytest.raises(FileExistsError):
        write_sample(path, sample)


SAMPLE = [SampledPair(f"p{i}", "0.99-1.00", 0.995, i % 2 == 0) for i in range(4)]
TEXTS = {f"p{i}": (f"question {i} one", f"question {i} two") for i in range(4)}


def run(tmp_path: Path, answers: list[str]) -> tuple[int, list[str]]:
    replies, shown = iter(answers), list[str]()

    def ask(prompt: str) -> str:
        shown.append(prompt)
        return next(replies)

    remaining = label(SAMPLE, TEXTS, tmp_path / "labels.jsonl", ask=ask, say=shown.append)
    return remaining, shown


def test_labels_every_pair_and_saves_each_answer(tmp_path: Path) -> None:
    remaining, _ = run(tmp_path, ["y", "", "n", "too narrow", "u", "", "Y", ""])
    assert remaining == 0
    labels = read_labels(tmp_path / "labels.jsonl")
    order = [i for i, _ in presentation_order(SAMPLE)]
    assert [labels[i]["judgment"] for i in order] == [
        "acceptable", "not_acceptable", "unsure", "acceptable",
    ]  # fmt: skip
    assert labels[order[1]]["note"] == "too narrow"


def test_shows_only_the_two_questions(tmp_path: Path) -> None:
    _, shown = run(tmp_path, ["y", ""] * 4)
    text = "\n".join(shown)
    for pair in SAMPLE:
        assert pair.id not in text
        assert str(pair.score) not in text
    assert "duplicate" not in text.lower()
    assert "question 0 one" in text and "question 0 two" in text


def test_quit_and_skip_leave_pairs_for_next_time(tmp_path: Path) -> None:
    assert run(tmp_path, ["s", "y", "", "q"])[0] == 3
    assert run(tmp_path, ["n", "", "n", "", "n", ""])[0] == 0
    assert len(read_labels(tmp_path / "labels.jsonl")) == 4


def test_unknown_answer_asks_again(tmp_path: Path) -> None:
    remaining, shown = run(tmp_path, ["maybe", "y", "", "q"])
    assert "Please answer y, n, u, s or q." in shown
    assert remaining == 3


def test_relabeling_by_adding_a_line_takes_the_last_answer(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    rows_ = [{"id": "p0", "judgment": "acceptable", "note": ""},
             {"id": "p0", "judgment": "unsure", "note": ""}]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows_))
    assert read_labels(path)["p0"]["judgment"] == "unsure"
    path.write_text('{"id": "p0", "judgment": "maybe", "note": ""}\n')
    with pytest.raises(ValueError, match="maybe"):
        read_labels(path)


def judged(*pairs: tuple[str, str]) -> dict[str, dict[str, str]]:
    return {i: {"id": i, "judgment": j, "note": ""} for i, j in pairs}


def test_tally_counts_agreement_both_ways() -> None:
    sample = [
        SampledPair("n1", "0.99-1.00", 0.995, False),
        SampledPair("n2", "0.99-1.00", 0.995, False),
        SampledPair("n3", "0.99-1.00", 0.995, False),
        SampledPair("d1", "0.99-1.00", 0.995, True),
        SampledPair("d2", "0.99-1.00", 0.995, True),
    ]
    labels = judged(
        ("n1", "acceptable"),  # QQP says not duplicate: disagrees
        ("n2", "not_acceptable"),  # agrees
        ("n3", "unsure"),
        ("d1", "acceptable"),  # agrees
    )
    cells = tally(sample, labels)
    assert len(cells) == 2 * len(BANDS)
    not_dup, dup = cells[0], cells[1]
    assert (not_dup.drawn, not_dup.acceptable, not_dup.not_acceptable, not_dup.unsure) == (
        3,
        1,
        1,
        1,
    )
    assert (not_dup.agree, not_dup.judged, not_dup.agreement) == (1, 2, 0.5)
    assert not_dup.interval == clopper_pearson(1, 2)
    assert (dup.drawn, dup.agree, dup.judged) == (2, 1, 1)
    assert cells[2].drawn == 0 and cells[2].agreement is None and cells[2].interval is None


def test_report_shows_progress_rates_and_caveats() -> None:
    sample = [
        SampledPair("n1", "0.99-1.00", 0.995, False),
        SampledPair("n2", "0.99-1.00", 0.995, False),
    ]
    text = report_markdown(tally(sample, judged(("n1", "not_acceptable"))))
    assert text.startswith("1 of 2 pairs labeled.")
    assert "| 0.99-1.00 | not duplicate | 1 of 2 | 0 | 1 | 0 | 1 of 1 (100%) | 3% to 100% |" in text
    assert "| 0.99-1.00 | duplicate | 0 of 0 | 0 | 0 | 0 | 0 of 0 (-) | - |" in text
    assert "can't be pooled" in text
