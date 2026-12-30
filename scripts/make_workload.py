"""Generate the benchmark query streams from QQP and summarize their repetition.

Usage: uv run python scripts/make_workload.py [--qqp data/qqp/QQP-clean.zip]

Writes one JSONL file per repetition level to data/workloads/ (gitignored, because
it contains QQP question text) and the aggregate numbers to docs/workload_stats.json.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from kura.datasets.qqp import read_labeled_pairs, verify_checksum
from kura.tune.pairs import from_qqp
from kura.workload import (
    CATALOG_SIZE,
    LEVELS,
    PARAPHRASE_SHARE,
    REQUESTS,
    SEED,
    build_catalog,
    describe,
    generate,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qqp", type=Path, default=Path("data/qqp/QQP-clean.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/workloads"))
    parser.add_argument("--stats", type=Path, default=Path("docs/workload_stats.json"))
    args = parser.parse_args(argv)

    verify_checksum(args.qqp)
    catalog = build_catalog(from_qqp(read_labeled_pairs(args.qqp)), size=CATALOG_SIZE, seed=SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    levels = {}
    for name, exponent in LEVELS.items():
        stream = generate(
            catalog,
            requests=REQUESTS,
            exponent=exponent,
            paraphrase_share=PARAPHRASE_SHARE,
            seed=SEED,
        )
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for query in stream:
                f.write(json.dumps(asdict(query), ensure_ascii=False) + "\n")
        levels[name] = {"exponent": exponent, **asdict(describe(stream))}
    report = {
        "seed": SEED,
        "catalog_size": CATALOG_SIZE,
        "paraphrase_share": PARAPHRASE_SHARE,
        "levels": levels,
    }
    args.stats.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
