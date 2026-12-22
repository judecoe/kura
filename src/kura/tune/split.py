"""Split labeled pairs into a tuning set and a held-out set, with no prompt on both sides.

A random split by pair would leak: in QQP, 111,774 questions appear in more than
one pair, so the held-out set would score prompts the threshold was tuned on.
Instead, prompts are nodes, pairs are edges, and each connected component goes
wholly to one side. Prompts are linked by normalized text (case and whitespace
folded), since QQP lists some texts under several question IDs and the model
scores case and spacing variants as identical anyway.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from kura.tune.pairs import LabeledPair


@dataclass(frozen=True)
class Split:
    tuning: list[LabeledPair]
    held_out: list[LabeledPair]


def normalize(text: str) -> str:
    """The text used to decide whether two prompts are the same prompt."""
    return " ".join(text.casefold().split())


def components(pairs: Sequence[LabeledPair]) -> list[list[LabeledPair]]:
    """Group pairs that share a prompt, directly or through other pairs. Each group
    is ordered by pair id, and groups by their first pair id, so the result
    doesn't depend on input order."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    for p in pairs:
        a, b = find(normalize(p.a)), find(normalize(p.b))
        if a != b:
            parent[a] = b
    groups: dict[str, list[LabeledPair]] = {}
    for p in pairs:
        groups.setdefault(find(normalize(p.a)), []).append(p)
    ordered = [sorted(g, key=lambda p: p.pair_id) for g in groups.values()]
    return sorted(ordered, key=lambda g: g[0].pair_id)


def split_pairs(pairs: Sequence[LabeledPair], *, seed: int, tuning_share: float = 0.5) -> Split:
    """Shuffle the components with `seed`, then fill the tuning set until it holds
    `tuning_share` of the pairs. The rest is held out."""
    if not 0 < tuning_share < 1:
        raise ValueError(f"tuning_share must be in (0, 1), got {tuning_share}")
    groups = components(pairs)
    random.Random(seed).shuffle(groups)
    tuning: list[LabeledPair] = []
    held_out: list[LabeledPair] = []
    for group in groups:
        side = tuning if len(tuning) < tuning_share * len(pairs) else held_out
        side.extend(group)
    if not tuning or not held_out:
        raise ValueError("too few groups of pairs to split")
    return Split(tuning, held_out)
