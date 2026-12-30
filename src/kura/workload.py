"""Generate query streams with known repetition, for the cache benchmarks.

A stream is a sequence of requests over a catalog of intents. An intent is one
labeled duplicate pair: its usual wording and one paraphrase. Popularity follows
a Zipf distribution (the intent at rank r has weight 1 / r**exponent), so a few
intents are asked often and most rarely. A larger exponent means more repetition.

No two intents share a prompt or are linked through other pairs, so a repeat in
the stream is always one we put there. Unlinked intents can still happen to mean
the same thing: QQP only labels the pairs it contains.

The exponents and the paraphrase share are assumptions, not measurements of real
traffic. Results depend on them, so report them next to every hit rate.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from collections.abc import Sequence
from dataclasses import dataclass

from kura.tune.pairs import LabeledPair
from kura.tune.split import components

# Fixed before any cache was measured on these streams.
LEVELS = {"low": 0.6, "medium": 0.9, "high": 1.2}
SEED = 20261212
CATALOG_SIZE = 10_000
REQUESTS = 10_000
PARAPHRASE_SHARE = 0.3


@dataclass(frozen=True)
class Intent:
    """One question, in two wordings labeled as duplicates."""

    pair_id: str
    prompt: str
    paraphrase: str


@dataclass(frozen=True)
class Query:
    """One request in a stream."""

    pair_id: str  # which intent it asks
    paraphrased: bool
    prompt: str


@dataclass(frozen=True)
class StreamStats:
    """What a stream contains, before any cache sees it.

    The two shares are ceilings for a cache that never evicts or expires and sees
    requests one at a time: `exact_repeat_share` for exact matching, and
    `intent_repeat_share` for a semantic cache that catches every paraphrase and
    makes no mistakes. The gap between them is the most semantic caching can add.
    """

    requests: int
    distinct_intents: int
    distinct_prompts: int
    exact_repeat_share: float
    intent_repeat_share: float
    sha256: str  # of the prompts in order, to show that two runs used the same stream


def build_catalog(pairs: Sequence[LabeledPair], *, size: int, seed: int) -> list[Intent]:
    """`size` intents in popularity order, most popular first.

    Each connected component of prompts gives at most one intent, its first
    duplicate pair by id. The result doesn't depend on the order of `pairs`.
    """
    candidates: list[Intent] = []
    for group in components(pairs):
        pair = next((p for p in group if p.acceptable and p.a != p.b), None)
        if pair is not None:
            candidates.append(Intent(pair.pair_id, pair.a, pair.b))
    if not 0 < size <= len(candidates):
        raise ValueError(f"size must be 1 to {len(candidates)} (unrelated intents), got {size}")
    return random.Random(seed).sample(candidates, size)


def generate(
    catalog: Sequence[Intent],
    *,
    requests: int,
    exponent: float,
    paraphrase_share: float,
    seed: int,
) -> list[Query]:
    """Draw `requests` queries: an intent by popularity, then its wording.

    Exponent 0 makes every intent equally likely.
    """
    if not catalog:
        raise ValueError("the catalog is empty")
    if requests < 1:
        raise ValueError(f"requests must be at least 1, got {requests}")
    if exponent < 0:
        raise ValueError(f"exponent must be at least 0, got {exponent}")
    if not 0 <= paraphrase_share <= 1:
        raise ValueError(f"paraphrase_share must be in [0, 1], got {paraphrase_share}")
    rng = random.Random(seed)
    cumulative = list(itertools.accumulate(1 / r**exponent for r in range(1, len(catalog) + 1)))
    chosen = rng.choices(catalog, cum_weights=cumulative, k=requests)
    stream: list[Query] = []
    for intent in chosen:
        paraphrased = rng.random() < paraphrase_share
        prompt = intent.paraphrase if paraphrased else intent.prompt
        stream.append(Query(intent.pair_id, paraphrased, prompt))
    return stream


def describe(stream: Sequence[Query]) -> StreamStats:
    """Count the repeats in a stream."""
    if not stream:
        raise ValueError("the stream is empty")
    n = len(stream)
    intents = len({q.pair_id for q in stream})
    prompts = len({q.prompt for q in stream})
    digest = hashlib.sha256()
    for q in stream:
        data = q.prompt.encode()
        digest.update(len(data).to_bytes(8))  # so ["ab", "c"] and ["a", "bc"] differ
        digest.update(data)
    return StreamStats(
        requests=n,
        distinct_intents=intents,
        distinct_prompts=prompts,
        # Every request is either the first of its kind or a repeat.
        exact_repeat_share=(n - prompts) / n,
        intent_repeat_share=(n - intents) / n,
        sha256=digest.hexdigest(),
    )
