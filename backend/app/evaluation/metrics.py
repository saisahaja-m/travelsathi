"""Standard retrieval metrics. All functions take a ranked list of ids and the set of relevant ids."""
from __future__ import annotations

from statistics import mean


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the k returned slots that hold a relevant chunk (denominator is k, even if fewer returned)."""
    if k <= 0:
        return 0.0
    return sum(1 for r in ranked[:k] if r in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of ALL relevant chunks found in the top k. Capped below 1 when |relevant| > k."""
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(r in relevant for r in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def summarize(per_question: list[dict[str, float]]) -> dict[str, float]:
    """Macro-average every metric across questions."""
    if not per_question:
        return {}
    return {k: round(mean(q[k] for q in per_question), 4) for k in per_question[0]}
