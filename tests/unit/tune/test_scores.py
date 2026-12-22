import gc
import threading
import time
import weakref
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from kura.cache.semantic import SemanticCache
from kura.embedding import OnnxEmbedder, Vector
from kura.tune.pairs import LabeledPair
from kura.tune.scores import cache_key, cached_scores, score_pairs
from tests.helpers import entry, key, unit

VECTORS: Mapping[str, Vector | None] = {
    "a": unit(1.0),
    "near": unit(0.96, 0.28),
    "far": unit(0.6, 0.8),
    "unreadable": None,
}


class CountingEmbed:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, text: str) -> Vector | None:
        with self._lock:
            self.calls.append(text)
        return VECTORS[text]


def pair(pair_id: str, a: str, b: str) -> LabeledPair:
    return LabeledPair(pair_id, a, b, acceptable=True)


PAIRS = [pair("1", "a", "near"), pair("2", "a", "far"), pair("3", "near", "unreadable")]


def test_scores_are_cosine_similarity_and_nan_when_unreadable() -> None:
    scores = score_pairs(PAIRS, CountingEmbed(), threads=2)
    assert scores[:2] == pytest.approx([0.96, 0.6])
    assert np.isnan(scores[2])


def test_each_distinct_prompt_is_embedded_once() -> None:
    embed = CountingEmbed()
    many = [pair(str(i), "a", "near") for i in range(10_000)]  # spans several batches
    score_pairs(many, embed, threads=4)
    assert sorted(embed.calls) == ["a", "near"]


def test_vectors_are_freed_after_their_last_use() -> None:
    """Only the prompts later batches still need are kept."""
    alive: dict[str, weakref.ref[Vector]] = {}

    def embed(text: str) -> Vector:
        vector = unit(1.0, float(len(alive) % 7))
        alive[text] = weakref.ref(vector)
        return vector

    shared = "used in the first and last batch"
    pairs = [pair(str(i), f"x{i}", f"y{i}") for i in range(9000)]
    pairs[0] = pair("0", shared, "y0")
    pairs[-1] = pair("8999", shared, "y8999")
    live_after_batch: list[int] = []

    def progress(_: int) -> None:
        gc.collect()
        live_after_batch.append(sum(ref() is not None for ref in alive.values()))

    score_pairs(pairs, embed, threads=2, progress=progress)
    # Of 18,000 vectors, a batch leaves only the shared prompt's, plus the batch's
    # last pair, which the loop's variables still point to.
    assert live_after_batch == [1 + 2, 1 + 2, 0 + 2]


def test_cache_is_used_only_for_identical_input(tmp_path: Path) -> None:
    embed = CountingEmbed()
    first, cached = cached_scores(PAIRS, "all-MiniLM-L6-v2", tmp_path, make_embed=lambda _: embed)
    again, cached_again = cached_scores(
        PAIRS, "all-MiniLM-L6-v2", tmp_path, make_embed=lambda _: embed
    )
    assert (cached, cached_again) == (False, True)
    np.testing.assert_array_equal(first, again)
    assert len(embed.calls) == 4  # nothing embedded the second time
    assert not list(tmp_path.glob("*.partial.npy"))


def test_cache_key_covers_model_text_and_order() -> None:
    base = cache_key(PAIRS, "all-MiniLM-L6-v2")
    assert cache_key(PAIRS, "bge-small-en-v1.5") != base
    assert cache_key(PAIRS[::-1], "all-MiniLM-L6-v2") != base
    assert cache_key([pair("1", "a ", "near"), *PAIRS[1:]], "all-MiniLM-L6-v2") != base
    # Moving text between the two prompts of a pair changes the key too.
    assert cache_key([pair("1", "ab", "c")], "all-MiniLM-L6-v2") != cache_key(
        [pair("1", "a", "bc")], "all-MiniLM-L6-v2"
    )


@pytest.mark.anyio
async def test_scores_match_what_the_gateway_sees() -> None:
    """The real model, through the semantic cache's own FAISS search."""
    prompts = ("How do I reset my password?", "What are the steps to change a forgotten password?")
    embedder = OnnxEmbedder("all-MiniLM-L6-v2", workers=1, threads_per_call=1)
    [score] = score_pairs([pair("1", *prompts)], embedder.embed_sync, threads=1)

    cache = SemanticCache(embedder, threshold=0.99, capacity=10)
    await cache.put(key(prompts[0]), entry(prompt=prompts[0], created_at=time.time()))
    lookup = await cache.get(key(prompts[1]))
    await cache.aclose()
    assert lookup.score == pytest.approx(score, abs=1e-6)
    assert score == pytest.approx(0.8257, abs=1e-3)  # the PyTorch reference value
