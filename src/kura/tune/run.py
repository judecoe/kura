"""`kura tune`, end to end: load, split, score, sweep, choose, check, write.

Output goes to <out-dir>/tune-<UTC timestamp>/:
  meta.json          inputs, settings, split sizes, model, machine, git commit
  result.json        the recommendation, and the near-miss pairs' scores
  sweep.json         every threshold on both sets
  scores.jsonl.gz    each pair's id, set, label and score (no prompt text)
  kura.env           gateway config, written only if the threshold was verified
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from kura.benchmarking import git_state, machine_info
from kura.datasets.adversarial import load_near_miss_pairs
from kura.datasets.qqp import read_labeled_pairs, sha256_file, verify_checksum
from kura.embedding import MODELS, ModelName
from kura.tune.pairs import LabeledPair, from_qqp, load_labeled_pairs
from kura.tune.scores import EmbedFn, Scores, cached_scores
from kura.tune.split import split_pairs
from kura.tune.sweep import TUNING_HEADROOM, Point, Recommendation, recommend, sweep

SEED = 20261212
CONFIDENCE = 0.95


@dataclass(frozen=True)
class TuneConfig:
    pairs_path: Path
    qqp: bool  # pairs_path is the GLUE QQP zip, not JSONL
    near_miss_path: Path | None  # None turns the near-miss rule off
    target: float = 0.05
    seed: int = SEED
    tuning_share: float = 0.5
    model: ModelName = "all-MiniLM-L6-v2"
    threads: int | None = None
    cache_dir: Path = Path("data/tune-cache")
    out_dir: Path = Path("bench/results")


def load_pairs(config: TuneConfig) -> list[LabeledPair]:
    if config.qqp:
        verify_checksum(config.pairs_path)
        return from_qqp(read_labeled_pairs(config.pairs_path))
    return load_labeled_pairs(config.pairs_path)


def tune(
    config: TuneConfig, make_embed: Callable[[ModelName], EmbedFn] | None = None
) -> tuple[Recommendation, Path]:
    """Run the whole tool. Returns the recommendation and the output directory."""
    if not TUNING_HEADROOM < config.target < 1:
        raise ValueError(f"target must be in ({TUNING_HEADROOM}, 1), got {config.target}")
    started = time.perf_counter()
    git = git_state()  # before writing anything
    pairs = load_pairs(config)
    split = split_pairs(pairs, seed=config.seed, tuning_share=config.tuning_share)
    ordered = split.tuning + split.held_out
    scores, from_cache = cached_scores(
        ordered, config.model, config.cache_dir, threads=config.threads, make_embed=make_embed
    )
    tuning_scores, held_out_scores = scores[: len(split.tuning)], scores[len(split.tuning) :]
    tuning = sweep(tuning_scores, [p.acceptable for p in split.tuning], confidence=CONFIDENCE)
    held_out = sweep(held_out_scores, [p.acceptable for p in split.held_out], confidence=CONFIDENCE)

    near_miss: list[dict[str, Any]] | None = None
    near_miss_scores: list[float] | None = None
    if config.near_miss_path is not None:
        near = [
            LabeledPair(p.pair_id, p.a, p.b, acceptable=False)
            for p in load_near_miss_pairs(config.near_miss_path)
        ]
        raw, _ = cached_scores(near, config.model, config.cache_dir, make_embed=make_embed)
        near_miss = [{"id": p.pair_id, "score": _number(s)} for p, s in zip(near, raw, strict=True)]
        near_miss_scores = [float(s) for s in raw if not math.isnan(s)]
    rec = recommend(tuning, held_out, config.target, near_miss_scores)

    out = _new_dir(config.out_dir, f"tune-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}")
    _write_json(out / "sweep.json", {"tuning": _points(tuning), "held_out": _points(held_out)})
    _write_scores(out / "scores.jsonl.gz", split.tuning, split.held_out, scores)
    _write_json(out / "result.json", _result(rec, near_miss))
    _write_json(
        out / "meta.json",
        _meta(config, git, len(pairs), split.tuning, split.held_out, scores, from_cache)
        | {"seconds": round(time.perf_counter() - started, 1)},
    )
    if rec.verified and rec.chosen is not None:
        (out / "kura.env").write_text(
            f"# From {out.name}: verified on held-out pairs, target {config.target}.\n"
            f"KURA_SEMANTIC_THRESHOLD={rec.chosen.threshold:.3f}\n"
            f"KURA_EMBED_MODEL={config.model}\n"
        )
    return rec, out


def summary(rec: Recommendation) -> str:
    """What a person reads at the end of a run."""

    def line(label: str, p: Point | None) -> str:
        if p is None:
            return f"{label}: none meets the target"
        rate, (_, upper) = p.false_hit_rate or 0.0, p.interval or (0.0, 0.0)
        return (
            f"{label}: {p.threshold:.3f}  false-hit rate {rate:.2%} (upper bound {upper:.2%}, "
            f"{p.false_hits:,} of {p.hits:,} hits)  hits {p.hit_share:.1%} of pairs, "
            f"{p.recall or 0:.1%} of acceptable pairs"
        )

    floor = "not checked" if rec.floor is None and rec.chosen is not None else rec.floor
    lines = [
        f"Target: upper bound of the 95% interval on the false-hit rate <= {rec.target:.1%}"
        f" on held-out pairs (<= {rec.target - TUNING_HEADROOM:.1%} to be chosen on tuning pairs)",
        line("Labels alone (tuning set)", rec.labels_only),
        "Near-miss pairs need a threshold of at least: "
        + ("no threshold works" if floor is None else str(floor)),
        line("Chosen (tuning set)", rec.chosen),
        line("Chosen (held-out set)", rec.held_out),
        "VERIFIED: kura.env written" if rec.verified else "NOT VERIFIED: no config written",
    ]
    return "\n".join(lines)


def _new_dir(parent: Path, name: str) -> Path:
    """A new directory, never an existing one: two runs in the same second get
    "-2" and so on, rather than one overwriting the other."""
    parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 1000):
        path = parent / (name if attempt == 1 else f"{name}-{attempt}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError(f"no free directory name for {parent / name}")


def _number(value: float) -> float | None:
    return None if math.isnan(value) else round(float(value), 6)


def _point(p: Point | None) -> dict[str, Any] | None:
    if p is None:
        return None
    return asdict(p) | {
        "false_hit_rate": p.false_hit_rate,
        "hit_share": p.hit_share,
        "recall": p.recall,
    }


def _points(points: Sequence[Point]) -> list[dict[str, Any] | None]:
    return [_point(p) for p in points]


def _result(rec: Recommendation, near_miss: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {
        "target": rec.target,
        "confidence": CONFIDENCE,
        "interval": "clopper-pearson, two-sided",
        "tuning_target": round(rec.target - TUNING_HEADROOM, 6),
        "verified": rec.verified,
        "labels_only_tuning": _point(rec.labels_only),
        "near_miss_floor": rec.floor,
        "chosen_tuning": _point(rec.chosen),
        "chosen_held_out": _point(rec.held_out),
        "near_miss_pairs": near_miss,
    }


def _meta(
    config: TuneConfig,
    git: dict[str, Any],
    n_pairs: int,
    tuning: Sequence[LabeledPair],
    held_out: Sequence[LabeledPair],
    scores: Scores,
    from_cache: bool,
) -> dict[str, Any]:
    spec = MODELS[config.model]
    near = config.near_miss_path
    return {
        "tool": "kura tune",
        "input": {
            "format": "qqp" if config.qqp else "jsonl",
            "file": config.pairs_path.name,
            "sha256": sha256_file(config.pairs_path),
            "pairs": n_pairs,
        },
        "near_miss": None if near is None else {"file": near.name, "sha256": sha256_file(near)},
        "split": {
            "seed": config.seed,
            "tuning_share": config.tuning_share,
            "by": "connected components of prompts (case and whitespace folded)",
            "tuning_pairs": len(tuning),
            "held_out_pairs": len(held_out),
        },
        "unreadable_pairs": int(np.isnan(scores).sum()),
        "model": {"name": config.model, "source": f"{spec.repo}@{spec.revision}/{spec.file}"},
        "target": config.target,
        "scores_from_cache": from_cache,
        "git": git,
        "machine": machine_info(),
        "packages": {p: version(p) for p in ("onnxruntime", "tokenizers", "numpy", "faiss-cpu")},
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def _write_scores(
    path: Path, tuning: Sequence[LabeledPair], held_out: Sequence[LabeledPair], scores: Scores
) -> None:
    labeled = [("tuning", p) for p in tuning] + [("held_out", p) for p in held_out]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for (side, p), s in zip(labeled, scores, strict=True):
            row = {"id": p.pair_id, "set": side, "acceptable": p.acceptable, "score": _number(s)}
            f.write(json.dumps(row) + "\n")


def main(config: TuneConfig) -> int:
    rec, out = tune(config)
    print(summary(rec))
    print(out, file=sys.stderr)
    return 0 if rec.verified else 1
