"""Ranking metrics: NDCG@k, MRR, and Hit@k.

All functions take a ranked list of item ids (best first) and a set of
relevant item ids (optionally with graded relevance). Pure stdlib so the
metrics are usable without any ML dependencies installed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Union

Relevance = Union[Sequence, set, frozenset, Mapping]


def _gain(item, relevant: Relevance) -> float:
    """Relevance gain for an item: graded if a mapping is given, else binary."""
    if isinstance(relevant, Mapping):
        return float(relevant.get(item, 0.0))
    return 1.0 if item in relevant else 0.0


def dcg_at_k(ranking: Sequence, relevant: Relevance, k: int) -> float:
    """Discounted cumulative gain of the top-k ranked items.

    Uses the standard formulation: sum of (2^rel - 1) / log2(rank + 1).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    dcg = 0.0
    for rank, item in enumerate(ranking[:k], start=1):
        gain = _gain(item, relevant)
        if gain:
            dcg += (2.0**gain - 1.0) / math.log2(rank + 1)
    return dcg


def ndcg_at_k(ranking: Sequence, relevant: Relevance, k: int) -> float:
    """Normalized DCG@k in [0, 1]. Returns 0.0 when there are no relevant items."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if isinstance(relevant, Mapping):
        ideal_gains = sorted((g for g in relevant.values() if g > 0), reverse=True)
    else:
        ideal_gains = [1.0] * len(set(relevant))
    if not ideal_gains:
        return 0.0
    ideal = sum(
        (2.0**gain - 1.0) / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_gains[:k], start=1)
    )
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(ranking, relevant, k) / ideal


def mrr(ranking: Sequence, relevant: Relevance) -> float:
    """Reciprocal rank of the first relevant item, 0.0 if none is ranked."""
    for rank, item in enumerate(ranking, start=1):
        if _gain(item, relevant) > 0:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(ranking: Sequence, relevant: Relevance, k: int) -> float:
    """1.0 if any relevant item appears in the top-k, else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    return 1.0 if any(_gain(item, relevant) > 0 for item in ranking[:k]) else 0.0


def aggregate(per_query: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Mean of each metric across queries. Empty input returns an empty dict."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {key: sum(q[key] for q in per_query) / len(per_query) for key in keys}
