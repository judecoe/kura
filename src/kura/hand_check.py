"""The hand-checked sample: how far QQP's duplicate labels are from answer acceptability.

About 100 tuning-set pairs are drawn, most of them at high scores, where a
threshold would be set, and split by QQP label within each score band. A person
then judges each pair blind (no score, no QQP label, random order): would one
answer serve both questions?

Question text is never written to a file: the QQP license is unresolved, so the
committed files hold pair IDs only, and the labeling prompt reads the text
straight from the zip. The held-out set is never sampled, so it stays a clean
check if the method changes later.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from kura.stats import clopper_pearson

SEED = 20261212


@dataclass(frozen=True)
class Band:
    name: str
    low: float  # inclusive
    high: float  # exclusive
    not_duplicate: int  # pairs to draw that QQP labels "not duplicate"
    duplicate: int


BANDS = (
    Band("0.99-1.00", 0.99, math.inf, 15, 10),
    Band("0.98-0.99", 0.98, 0.99, 15, 10),
    Band("0.95-0.98", 0.95, 0.98, 10, 10),
    Band("0.90-0.95", 0.90, 0.95, 5, 5),
    Band("0.80-0.90", 0.80, 0.90, 5, 5),
    Band("below 0.80", -math.inf, 0.80, 5, 5),
)


@dataclass(frozen=True)
class SampledPair:
    """One drawn pair, without its text."""

    id: str
    band: str
    score: float
    qqp_duplicate: bool


def draw_sample(rows: Iterable[dict[str, object]], seed: int = SEED) -> list[SampledPair]:
    """Draw the sample from a tune run's scores.jsonl rows. Only tuning-set pairs
    with a score are eligible. Raises ValueError if a cell has too few pairs."""
    cells: dict[tuple[str, bool], list[SampledPair]] = {}
    for row in rows:
        score = row["score"]
        if row["set"] != "tuning" or not isinstance(score, float):
            continue
        band = next(b for b in BANDS if b.low <= score < b.high)
        duplicate = bool(row["acceptable"])
        pair = SampledPair(str(row["id"]), band.name, score, duplicate)
        cells.setdefault((band.name, duplicate), []).append(pair)
    rng = random.Random(seed)
    sample: list[SampledPair] = []
    for band in BANDS:
        for duplicate, wanted in ((False, band.not_duplicate), (True, band.duplicate)):
            # Sorted first, so the draw depends on the data and seed, not file order.
            pool = sorted(cells.get((band.name, duplicate), []), key=lambda p: p.id)
            if len(pool) < wanted:
                raise ValueError(f"band {band.name}: only {len(pool)} pairs, need {wanted}")
            sample += rng.sample(pool, wanted)
    return sample


def write_sample(path: Path, sample: Sequence[SampledPair]) -> None:
    """Write the sample. Refuses to replace an existing one, because labels refer to it."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; delete it first to draw a new sample")
    path.write_text("".join(json.dumps(asdict(p)) + "\n" for p in sample))


def read_sample(path: Path) -> list[SampledPair]:
    return [SampledPair(**json.loads(line)) for line in path.read_text().splitlines()]


class Judgment(StrEnum):
    ACCEPTABLE = "acceptable"
    NOT_ACCEPTABLE = "not_acceptable"
    UNSURE = "unsure"


KEYS = {"y": Judgment.ACCEPTABLE, "n": Judgment.NOT_ACCEPTABLE, "u": Judgment.UNSURE}


def read_labels(path: Path) -> dict[str, dict[str, str]]:
    """Labels by pair ID. The last line wins, so a pair can be relabeled by adding
    a line."""
    if not path.exists():
        return {}
    labels: dict[str, dict[str, str]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        Judgment(row["judgment"])  # raises on a value that isn't one of the three
        labels[row["id"]] = row
    return labels


def presentation_order(sample: Sequence[SampledPair], seed: int = SEED) -> list[tuple[str, bool]]:
    """Each pair's ID and whether to show its questions swapped. Shuffled, so
    bands and labels arrive mixed and the order gives nothing away."""
    rng = random.Random(seed + 1)
    order = [(p.id, rng.random() < 0.5) for p in sample]
    rng.shuffle(order)
    return order


QUESTION = "Would one answer serve both questions?"


def label(
    sample: Sequence[SampledPair],
    texts: dict[str, tuple[str, str]],
    labels_path: Path,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> int:
    """Ask about every unlabeled pair, saving each answer as it is given. Shows
    only the two questions. Returns how many pairs are still unlabeled."""
    done = read_labels(labels_path)
    todo = [(i, swap) for i, swap in presentation_order(sample) if i not in done]
    say(f"{len(sample) - len(todo)} of {len(sample)} pairs labeled. {QUESTION}")
    say("Answer y (yes), n (no) or u (unsure); s skips, q stops. You can resume any time.")
    for position, (pair_id, swap) in enumerate(todo, start=1):
        first, second = texts[pair_id][::-1] if swap else texts[pair_id]
        say(f"\n[{position} of {len(todo)} left]\n  1: {first}\n  2: {second}")
        while (key := ask(f"{QUESTION} [y/n/u/s/q] ").strip().lower()) not in {*KEYS, "s", "q"}:
            say("Please answer y, n, u, s or q.")
        if key == "q":
            break
        if key == "s":
            continue
        note = ask("Note (optional; please don't quote the questions): ").strip()
        row = {"id": pair_id, "judgment": KEYS[key].value, "note": note}
        with labels_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        done[pair_id] = row
    remaining = sum(1 for p in sample if p.id not in done)
    say(f"\n{len(sample) - remaining} of {len(sample)} labeled.")
    return remaining


@dataclass(frozen=True)
class Cell:
    """Your judgments for one score band and one QQP label."""

    band: str
    qqp_duplicate: bool
    drawn: int
    acceptable: int
    not_acceptable: int
    unsure: int

    @property
    def judged(self) -> int:
        """Pairs with a yes or no; unsure ones are left out of the rates."""
        return self.acceptable + self.not_acceptable

    @property
    def agree(self) -> int:
        """QQP's "duplicate" agrees with "acceptable", "not duplicate" with "not acceptable"."""
        return self.acceptable if self.qqp_duplicate else self.not_acceptable

    @property
    def agreement(self) -> float | None:
        return self.agree / self.judged if self.judged else None

    @property
    def interval(self) -> tuple[float, float] | None:
        return clopper_pearson(self.agree, self.judged) if self.judged else None


def tally(sample: Sequence[SampledPair], labels: dict[str, dict[str, str]]) -> list[Cell]:
    """One Cell per band and QQP label, in band order, not duplicate first."""
    cells = []
    for band in BANDS:
        for duplicate in (False, True):
            ids = [p.id for p in sample if p.band == band.name and p.qqp_duplicate is duplicate]
            judgments = [Judgment(labels[i]["judgment"]) for i in ids if i in labels]
            cells.append(
                Cell(
                    band.name,
                    duplicate,
                    len(ids),
                    judgments.count(Judgment.ACCEPTABLE),
                    judgments.count(Judgment.NOT_ACCEPTABLE),
                    judgments.count(Judgment.UNSURE),
                )
            )
    return cells


def report_markdown(cells: Sequence[Cell]) -> str:
    """The table for docs, with the caveats it needs."""
    labeled = sum(c.judged + c.unsure for c in cells)
    drawn = sum(c.drawn for c in cells)
    lines = [
        f"{labeled} of {drawn} pairs labeled.",
        "",
        "| Score band | QQP label | Labeled | Acceptable | Not acceptable | Unsure "
        "| QQP agrees with you | 95% interval |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        rate = "-" if c.agreement is None else f"{c.agreement:.0%}"
        interval = "-" if c.interval is None else f"{c.interval[0]:.0%} to {c.interval[1]:.0%}"
        name = "duplicate" if c.qqp_duplicate else "not duplicate"
        lines.append(
            f"| {c.band} | {name} | {c.judged + c.unsure} of {c.drawn} | {c.acceptable} "
            f"| {c.not_acceptable} | {c.unsure} | {c.agree} of {c.judged} ({rate}) | {interval} |"
        )
    lines += [
        "",
        "Unsure answers are left out of the agreement rate. Bands are sampled at different "
        "rates, so the rows can't be pooled into one figure without weighting. Intervals are "
        "two-sided Clopper-Pearson; with 5 to 15 pairs per row they are wide.",
    ]
    return "\n".join(lines)
