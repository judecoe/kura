"""Command-line entry point (`kura`)."""

import argparse
from pathlib import Path
from typing import get_args

from kura import __version__
from kura.embedding import ModelName
from kura.tune.run import SEED, TuneConfig
from kura.tune.run import main as run_tune

NEAR_MISS_FILE = Path("tests/adversarial/near_miss.jsonl")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(prog="kura", description=__doc__)
    parser.add_argument("--version", action="version", version=f"kura {__version__}")
    commands = parser.add_subparsers(dest="command")

    tune = commands.add_parser(
        "tune",
        help="choose a similarity threshold from labeled pairs",
        description="Split labeled prompt pairs, sweep thresholds on one half, and "
        "check the loosest one that meets the target on the other. Exits 1 if no "
        "threshold is verified.",
    )
    source = tune.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path, help='JSONL of {"id", "a", "b", "acceptable"}')
    source.add_argument("--qqp", type=Path, help="the GLUE QQP zip (checksum verified)")
    tune.add_argument(
        "--near-miss",
        type=Path,
        default=NEAR_MISS_FILE,
        help="pairs that must never hit (default: %(default)s)",
    )
    tune.add_argument("--no-near-miss", action="store_true", help="skip the near-miss rule")
    tune.add_argument(
        "--target",
        type=float,
        default=0.05,
        help="largest allowed upper bound on the false-hit rate (default: %(default)s)",
    )
    tune.add_argument("--seed", type=int, default=SEED)
    tune.add_argument("--tuning-share", type=float, default=0.5)
    tune.add_argument("--model", choices=get_args(ModelName.__value__), default="all-MiniLM-L6-v2")
    tune.add_argument("--threads", type=int, help="embedding threads (default: up to 8)")
    tune.add_argument("--cache-dir", type=Path, default=Path("data/tune-cache"))
    tune.add_argument("--out-dir", type=Path, default=Path("bench/results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "tune":
        return 0
    if not args.no_near_miss and not args.near_miss.exists():
        parser.error(f"near-miss file {args.near_miss} not found (or pass --no-near-miss)")
    config = TuneConfig(
        pairs_path=args.qqp or args.pairs,
        qqp=args.qqp is not None,
        near_miss_path=None if args.no_near_miss else args.near_miss,
        target=args.target,
        seed=args.seed,
        tuning_share=args.tuning_share,
        model=args.model,
        threads=args.threads,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
    )
    return run_tune(config)
