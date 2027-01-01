"""Turn prompts into unit vectors with a small local model, run by onnxruntime.

The semantic cache trusts these vectors, so the embedder refuses any prompt the
model can't fully read (see `embed`). Two different prompts that look the same
to the model score 1.0, and no similarity threshold can tell them apart.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from kura.threads import BoundedPool

# onnxruntime reports usage to Microsoft by default, starting when it is imported, so
# this has to come first. Nothing else in Kura may import onnxruntime.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
import onnxruntime

type Vector = npt.NDArray[np.float32]
type ModelName = Literal["bge-small-en-v1.5", "all-MiniLM-L6-v2"]

# Far more text than any model here can read. Rejecting it before tokenizing
# keeps one huge prompt from tying up an embedding thread.
MAX_CHARS = 10_000


class Embedder(Protocol):
    """Embeds one prompt at a time, off the event loop."""

    @property
    def dim(self) -> int: ...

    async def embed(self, text: str) -> Vector | None:
        """A unit vector, or None if the model can't represent the whole text."""
        ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class ModelSpec:
    """An ONNX model on Hugging Face, pinned to a commit so vectors never change."""

    repo: str
    revision: str
    file: str
    dim: int
    max_tokens: int  # longest input the model was built for, special tokens included
    pooling: Literal["cls", "mean"]


MODELS: dict[ModelName, ModelSpec] = {
    "bge-small-en-v1.5": ModelSpec(
        repo="qdrant/bge-small-en-v1.5-onnx-q",
        revision="aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        file="model_optimized.onnx",
        dim=384,
        max_tokens=512,
        pooling="cls",
    ),
    # The default: bge-small missed the overhead budget (docs/decisions.md).
    "all-MiniLM-L6-v2": ModelSpec(
        repo="qdrant/all-MiniLM-L6-v2-onnx",
        revision="d13954661f83248295ba75c1ed411eef3b7b936e",
        file="model.onnx",
        dim=384,
        max_tokens=256,
        pooling="mean",
    ),
}


class OnnxEmbedder:
    """Runs a model on a small thread pool. onnxruntime releases the GIL while it
    computes, so threads run in parallel and the event loop stays free."""

    def __init__(self, model: ModelName, *, workers: int = 2, threads_per_call: int = 3) -> None:
        """Load the model, downloading it the first time. Raises if it can't.

        Keep workers * threads_per_call at or below the number of physical cores.
        Past that, embeddings slow down each other and the event loop.
        `threads_per_call` is onnxruntime's intra-op setting; 0 means one per core.
        """
        self._spec = MODELS[model]
        # Compiled tokenizers can't be changed, so the threads can share this one.
        self._tokenizer = Tokenizer.from_file(self._fetch("tokenizer.json")).compile()
        self._unknown_id = self._tokenizer.token_to_id("[UNK]")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads_per_call
        # By default, idle threads spin while they wait for more work, which takes
        # CPU time from the event loop in the same process.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = onnxruntime.InferenceSession(
            self._fetch(self._spec.file), options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._pool = BoundedPool(workers, name="kura-embed")

    def _fetch(self, filename: str) -> str:
        """Local path of a model file. Needs no network once it is cached."""
        return hf_hub_download(self._spec.repo, filename, revision=self._spec.revision)

    @property
    def dim(self) -> int:
        return self._spec.dim

    async def embed(self, text: str) -> Vector | None:
        return await self._pool.run(lambda: self.embed_sync(text))

    def embed_sync(self, text: str) -> Vector | None:
        """Embed on the calling thread. Returns None if the text is longer than the
        model reads, or has a character it doesn't know: every such character
        becomes the same [UNK] token, so prompts differing only there look equal."""
        if len(text) > MAX_CHARS:
            return None
        encoding = self._tokenizer.encode(
            text,
            truncation=None,  # so a long prompt is seen as long, and rejected below
            padding=None,
            encode_special_tokens=True,  # a "[SEP]" in a prompt is text, not a control token
        )
        if len(encoding.ids) > self._spec.max_tokens or self._unknown_id in encoding.ids:
            return None
        inputs = {
            "input_ids": encoding.ids,
            "attention_mask": encoding.attention_mask,
            "token_type_ids": encoding.type_ids,
        }
        feed = {
            name: np.array([values], dtype=np.int64)
            for name, values in inputs.items()
            if name in self._input_names
        }
        output: Any = self._session.run(None, feed)[0]
        tokens: Vector = output[0]  # one vector per token
        pooled = tokens[0] if self._spec.pooling == "cls" else tokens.mean(axis=0)
        unit: Vector = (pooled / np.linalg.norm(pooled)).astype(np.float32)
        return unit

    async def aclose(self) -> None:
        self._pool.shutdown()
