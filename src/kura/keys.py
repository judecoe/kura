"""Namespace and cache keys.

A namespace is the partition semantic lookups never cross. Two requests share
one only if everything that can change the answer, except the user message,
is identical. Keys are sha256 over canonical JSON. Never Python's hash(),
which is salted per process, because Redis keys must survive restarts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Bump to orphan every persisted key when the key format or the meaning of a
# field changes. Old entries then simply miss and expire via TTL.
KEY_VERSION = 1


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 kept, NaN rejected."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(text: str) -> str:
    """Hex sha256 of the UTF-8 encoding of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


NO_SYSTEM_PROMPT = sha256_hex("")


def system_prompt_digest(role: str, text: str) -> str:
    """Digest of a system or developer message.

    The role is part of the digest because some models treat `developer` and
    `system` differently. An empty system message hashes differently from
    having none (NO_SYSTEM_PROMPT), since the model sees them differently too.
    """
    return sha256_hex(canonical_json({"role": role, "content": text}))


@dataclass(frozen=True)
class Namespace:
    """Partition for cache entries. Build it with `Namespace.build`."""

    model_identity: str
    system_prompt_sha256: str
    generation: tuple[tuple[str, str], ...]  # sorted (field, canonical JSON value)
    response_format: str  # canonical JSON, or "" if absent

    def __post_init__(self) -> None:
        names = [name for name, _ in self.generation]
        if names != sorted(set(names)):
            raise ValueError("generation settings must be sorted with unique names")
        if not self.model_identity:
            raise ValueError("model_identity must be non-empty")

    @classmethod
    def build(
        cls,
        *,
        model_identity: str,
        system_prompt_sha256: str,
        generation: Mapping[str, Any],
        response_format: Mapping[str, Any] | None,
    ) -> Namespace:
        """Canonicalize inputs. Settings whose value is None are dropped, so
        "unset" and "explicitly null" produce the same key."""
        settings = tuple(
            sorted(
                (name, canonical_json(value))
                for name, value in generation.items()
                if value is not None
            )
        )
        fmt = canonical_json(response_format) if response_format is not None else ""
        return cls(model_identity, system_prompt_sha256, settings, fmt)

    def digest(self) -> str:
        """Stable hex sha256 identifying this namespace."""
        return sha256_hex(
            canonical_json(
                {
                    "v": KEY_VERSION,
                    "model": self.model_identity,
                    "system": self.system_prompt_sha256,
                    "generation": [list(item) for item in self.generation],
                    "response_format": self.response_format,
                }
            )
        )


@dataclass(frozen=True)
class CacheKey:
    """What both caches look up: a namespace plus the user's prompt text.

    The exact cache hashes it; the semantic cache embeds `prompt` and searches
    only within `namespace`. The prompt is byte-exact: no trimming or case
    folding, which would quietly be a small, unmeasured semantic cache.
    """

    namespace: Namespace
    prompt: str

    def exact_digest(self) -> str:
        """Hex sha256 used as the exact-match (Redis) key."""
        # The namespace digest has a fixed length, so plain concatenation is
        # already unambiguous; the separator is belt and braces.
        return sha256_hex(self.namespace.digest() + "\x00" + self.prompt)
