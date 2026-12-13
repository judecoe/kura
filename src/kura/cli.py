"""Command-line entry point (`kura`). Subcommands arrive with their features."""

import argparse

from kura import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(prog="kura", description=__doc__)
    parser.add_argument("--version", action="version", version=f"kura {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    build_parser().parse_args(argv)
    return 0
