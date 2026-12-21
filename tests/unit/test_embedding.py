"""The real models. They are downloaded once (about 150 MB), then cached."""

import asyncio
from collections.abc import Iterator
from typing import get_args

import numpy as np
import pytest

from kura.embedding import MAX_CHARS, MODELS, ModelName, OnnxEmbedder, Vector

pytestmark = pytest.mark.anyio

PAIRS = [
    ("How do I reset my password?", "What are the steps to change a forgotten password?"),
    ("Should I use a mutex here?", "Should I not use a mutex here?"),
    ("What is the capital of France?", "How do I bake bread?"),
]
# Cosine similarities of PAIRS from the original PyTorch models
# (sentence-transformers 6.3.0), so our own tokenizing and pooling code is
# checked against someone else's.
TORCH_SIMILARITY: dict[ModelName, list[float]] = {
    "bge-small-en-v1.5": [0.8932, 0.9826, 0.3444],
    "all-MiniLM-L6-v2": [0.8257, 0.9913, 0.1481],
}


@pytest.fixture(scope="module", params=get_args(ModelName.__value__))
def model(request: pytest.FixtureRequest) -> ModelName:
    name: ModelName = request.param
    return name


@pytest.fixture(scope="module")
def embedder(model: ModelName) -> Iterator[OnnxEmbedder]:
    embedder = OnnxEmbedder(model, workers=2)
    yield embedder
    asyncio.run(embedder.aclose())


def _embed(embedder: OnnxEmbedder, text: str) -> Vector:
    vector = embedder.embed_sync(text)
    assert vector is not None
    return vector


def test_similarities_match_the_original_model(embedder: OnnxEmbedder, model: ModelName) -> None:
    ours = [float(_embed(embedder, a) @ _embed(embedder, b)) for a, b in PAIRS]
    assert ours == pytest.approx(TORCH_SIMILARITY[model], abs=0.002)


async def test_vectors_are_unit_length_and_repeatable(embedder: OnnxEmbedder) -> None:
    texts = [a for a, _ in PAIRS] * 8
    vectors = await asyncio.gather(*(embedder.embed(t) for t in texts))
    for text, vector in zip(texts, vectors, strict=True):
        assert vector is not None
        assert vector.shape == (embedder.dim,)
        assert vector.dtype == np.float32
        assert float(vector @ vector) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(vector, _embed(embedder, text), atol=1e-6)


def test_rejects_prompts_longer_than_the_model_reads(
    embedder: OnnxEmbedder, model: ModelName
) -> None:
    """Cut off at the limit, prompts that differ only at the end would score 1.0."""
    limit = MODELS[model].max_tokens
    # "word" is one token; [CLS] and [SEP] take two more.
    assert embedder.embed_sync(" ".join(["word"] * (limit - 2))) is not None
    assert embedder.embed_sync(" ".join(["word"] * (limit - 1))) is None
    assert embedder.embed_sync(" " * (MAX_CHARS + 1)) is None


def test_rejects_prompts_with_characters_the_model_does_not_know(embedder: OnnxEmbedder) -> None:
    """All of them become the same token, so these two would score 1.0."""
    assert embedder.embed_sync("What does 🔒 mean?") is None
    assert embedder.embed_sync("What does 🫠 mean?") is None


def test_control_tokens_in_a_prompt_are_plain_text(embedder: OnnxEmbedder) -> None:
    plain, tricky = _embed(embedder, "hello world"), _embed(embedder, "hello [SEP] world")
    assert float(plain @ tricky) < 0.999


def test_empty_prompt_embeds(embedder: OnnxEmbedder) -> None:
    assert embedder.embed_sync("") is not None
