"""Download (if needed), verify, and summarize the labeled QQP pairs.

Usage: uv run python scripts/inspect_qqp.py [--data-dir data/qqp] [--out docs/qqp_stats.json]

Writes summary statistics as JSON and prints a fixed-seed sample of pairs for
reading by eye. The zip is verified against a pinned sha256 before use.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

from kura.datasets.qqp import QQP_URL, read_labeled_pairs, summarize, verify_checksum

SAMPLE_SEED = 20261212
SAMPLE_PER_LABEL = 8


def download(url: str, dest: Path) -> None:
    """Fetch url to dest via a temporary file, so a partial download never looks complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as f:  # noqa: S310 (fixed https URL)
        while chunk := response.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/qqp"))
    parser.add_argument("--out", type=Path, default=Path("docs/qqp_stats.json"))
    args = parser.parse_args(argv)

    zip_path: Path = args.data_dir / "QQP-clean.zip"
    if not zip_path.exists():
        print(f"downloading {QQP_URL} -> {zip_path}", file=sys.stderr)
        download(QQP_URL, zip_path)
    verify_checksum(zip_path)

    pairs = read_labeled_pairs(zip_path)
    summary = summarize(pairs)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    rng = random.Random(SAMPLE_SEED)
    for label in (True, False):
        pool = [p for p in pairs if p.is_duplicate is label]
        print(f"\n--- sample: is_duplicate={label} (seed {SAMPLE_SEED}) ---")
        for p in rng.sample(pool, SAMPLE_PER_LABEL):
            print(f"[{p.pair_id}] {p.question1!r}\n        {p.question2!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
