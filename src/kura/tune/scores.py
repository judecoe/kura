"""Similarity scores for labeled pairs, computed exactly as the gateway would.

Each distinct prompt is embedded once, byte for byte, with the same code the
gateway uses (`OnnxEmbedder.embed_sync`). A prompt the gateway refuses to embed
(too long, or with a character the model doesn't know) can never produce a hit,
so its pairs score NaN and count as misses.

Embedding QQP takes several minutes, so scores are cached on disk. The cache key
covers the model's pinned revision and every pair's text, so a cached file can
only ever be read back for exactly the same input.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt

from kura.embedding import MODELS, ModelName, OnnxEmbedder, Vector
from kura.tune.pairs import LabeledPair

type Scores = npt.NDArray[np.float64]
type EmbedFn = Callable[[str], Vector | None]

BATCH_PAIRS = 4096


def score_pairs(
    pairs: Sequence[LabeledPair],
    embed: EmbedFn,
    *,
    threads: int,
    progress: Callable[[int], None] | None = None,
) -> Scores:
    """Cosine similarity of each pair, NaN where a prompt can't be embedded.

    Works through the pairs in batches. A vector is kept only until the last pair
    that uses it, so memory follows the prompts still needed, not all of them.
    """
    uses = Counter(text for p in pairs for text in (p.a, p.b))
    vectors: dict[str, Vector | None] = {}
    scores = np.full(len(pairs), np.nan)
    with ThreadPoolExecutor(threads, thread_name_prefix="kura-tune") as pool:
        for start in range(0, len(pairs), BATCH_PAIRS):
            batch = pairs[start : start + BATCH_PAIRS]
            needed = list(dict.fromkeys(t for p in batch for t in (p.a, p.b) if t not in vectors))
            vectors.update(zip(needed, pool.map(embed, needed), strict=True))
            for i, p in enumerate(batch, start=start):
                a, b = vectors[p.a], vectors[p.b]
                if a is not None and b is not None:
                    scores[i] = float(np.dot(a, b))
                for text in (p.a, p.b):
                    uses[text] -= 1
                    if uses[text] == 0:
                        del vectors[text]
            if progress is not None:
                progress(start + len(batch))
    return scores


def load_model(model: ModelName) -> EmbedFn:
    """The real model, set up for throughput: one intra-op thread per embedding
    and many embeddings at once, unlike the gateway's latency setup. Vectors are
    the same either way."""
    return OnnxEmbedder(model, workers=1, threads_per_call=1).embed_sync


def cache_key(pairs: Sequence[LabeledPair], model: ModelName) -> str:
    """Changes whenever the model revision or any pair's text or order does."""
    spec = MODELS[model]
    digest = hashlib.sha256(f"{spec.repo}@{spec.revision}/{spec.file}\n".encode())
    for p in pairs:
        for text in (p.a, p.b):
            encoded = text.encode()
            # Length-prefixed, so no two different inputs hash alike.
            digest.update(len(encoded).to_bytes(8, "big") + encoded)
    return digest.hexdigest()[:24]


def cached_scores(
    pairs: Sequence[LabeledPair],
    model: ModelName,
    cache_dir: Path,
    *,
    threads: int | None = None,
    make_embed: Callable[[ModelName], EmbedFn] | None = None,
) -> tuple[Scores, bool]:
    """Scores for `pairs` and whether they came from the cache. Computes and
    stores them if needed, loading the model only then. `make_embed` replaces
    the real model (tests)."""
    path = cache_dir / f"scores-{model}-{cache_key(pairs, model)}.npy"
    if path.exists():
        scores: Scores = np.load(path)
        if scores.shape == (len(pairs),):
            return scores, True
    embed = (make_embed or load_model)(model)
    threads = threads or min(8, os.cpu_count() or 1)
    total = len(pairs)

    def progress(done: int) -> None:
        print(f"\rscored {done:,} of {total:,} pairs", end="", file=sys.stderr, flush=True)

    scores = score_pairs(pairs, embed, threads=threads, progress=progress)
    print(file=sys.stderr)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npy")
    np.save(partial, scores)
    partial.replace(path)  # a crash mid-write never leaves a cache file behind
    return scores, False
