"""The hand-checked QQP sample.

  uv run python scripts/hand_check.py sample   draw the sample (once; IDs only)
  uv run python scripts/hand_check.py label    label it, blind; resumable

The sample comes from a committed `kura tune` run, and labels go to
docs/hand_check_labels.jsonl. Question text is read from the QQP zip and only
ever shown in the terminal.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from kura.datasets.qqp import read_labeled_pairs, verify_checksum
from kura.hand_check import draw_sample, label, read_sample, write_sample

TUNE_RUN = Path("bench/results/tune-20261222T054047Z")
SAMPLE = Path("docs/hand_check_sample.jsonl")
LABELS = Path("docs/hand_check_labels.jsonl")
QQP_ZIP = Path("data/qqp/QQP-clean.zip")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "label"])
    args = parser.parse_args(argv)
    if args.command == "sample":
        with gzip.open(TUNE_RUN / "scores.jsonl.gz", "rt") as f:
            sample = draw_sample(json.loads(line) for line in f)
        write_sample(SAMPLE, sample)
        print(f"{len(sample)} pairs written to {SAMPLE}")
        return 0
    sample = read_sample(SAMPLE)
    verify_checksum(QQP_ZIP)
    wanted = {p.id for p in sample}
    texts = {
        str(p.pair_id): (p.question1, p.question2)
        for p in read_labeled_pairs(QQP_ZIP)
        if str(p.pair_id) in wanted
    }
    label(sample, texts, LABELS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
