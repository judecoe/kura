"""Pool overhead runs: one p95 and one set of timeout counts for all their requests.

Refuses runs that differ in machine, commit or settings, so commit the results only
after the last run.

Usage: uv run python bench/pool.py bench/results/overhead-A bench/results/overhead-B ...
           [--concurrency 16]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kura.pooling import PoolError, load_run, pool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pool overhead runs")
    parser.add_argument("runs", type=Path, nargs="+", help="results directories")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        result = pool([load_run(path) for path in args.runs], args.concurrency)
    except (OSError, PoolError) as exc:
        print(f"can't pool: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
