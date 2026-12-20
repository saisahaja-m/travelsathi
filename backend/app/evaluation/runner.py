"""Retrieval + gate evaluation. Needs no paid API and no LLM: only the index and embedder.

One permissive retrieval per question (gate disabled) yields both the ranking and the two gate signals
(best cosine, best query-term coverage). The gate decision for ANY threshold pair is then computed offline,
which is how thresholds are calibrated without re-running retrieval.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from app.evaluation import metrics as M
from app.evaluation.dataset import Question
from app.rag.retriever import Retriever

KS = (1, 3, 5)


@contextmanager
def permissive(retriever: Retriever, **overrides) -> Iterator[Retriever]:
    """Temporarily open the gate (and optionally change mode/fusion) so rankings and raw signals are visible."""
    saved = {a: getattr(retriever, a) for a in ("threshold", "min_coverage", "mode", "fusion")}
    retriever.threshold, retriever.min_coverage = -1.0, 0.0
    for k, v in overrides.items():
        setattr(retriever, k, v)
    try:
        yield retriever
    finally:
        for a, v in saved.items():
            setattr(retriever, a, v)


@dataclass
class Probe:
    q: Question
    ranked: list[str]
    ranked_docs: list[str]
    relevant: set[str]
    top_vec: float
    top_cov: float


def probe(retriever: Retriever, questions: list[Question], k: int = max(KS), **overrides) -> list[Probe]:
    chunks = retriever.store.chunks
    out = []
    with permissive(retriever, **overrides):
        for q in questions:
            res = retriever.retrieve(q.question, top_k=k)
            out.append(Probe(q, [c.chunk.chunk_id for c in res.chunks], [c.chunk.doc_id for c in res.chunks],
                             q.relevant_chunk_ids(chunks), res.top_vector_score, res.top_coverage))
    return out


def ranking_metrics(probes: list[Probe]) -> dict[str, float]:
    rows = []
    for p in (x for x in probes if x.q.answerable):
        row: dict[str, float] = {"mrr": M.reciprocal_rank(p.ranked, p.relevant)}
        for k in KS:
            row[f"precision@{k}"] = M.precision_at_k(p.ranked, p.relevant, k)
            row[f"recall@{k}"] = M.recall_at_k(p.ranked, p.relevant, k)
            row[f"hit@{k}"] = M.hit_at_k(p.ranked, p.relevant, k)
            row[f"doc_hit@{k}"] = 1.0 if set(p.ranked_docs[:k]) & set(p.q.expected_docs) else 0.0
        rows.append(row)
    out = M.summarize(rows)
    out["n_answerable"] = len(rows)
    return out


def gate_open(p: Probe, threshold: float, coverage: float, use_vector: bool = True) -> bool:
    return bool(p.ranked) and (not use_vector or p.top_vec >= threshold) and p.top_cov >= coverage


def gate_metrics(probes: list[Probe], threshold: float, coverage: float, use_vector: bool = True, k: int = 5) -> dict[str, float]:
    ans = [p for p in probes if p.q.answerable]
    neg = [p for p in probes if not p.q.answerable]
    answered = [p for p in ans if gate_open(p, threshold, coverage, use_vector)]
    good = [p for p in answered if M.hit_at_k(p.ranked, p.relevant, k)]
    abstained = [p for p in neg if not gate_open(p, threshold, coverage, use_vector)]
    ans_rate = len(answered) / len(ans) if ans else 0.0
    abst_rate = len(abstained) / len(neg) if neg else 0.0
    return {
        "threshold": threshold, "coverage": coverage,
        "answerable_pass_rate": round(ans_rate, 4),                          # want high
        "answerable_pass_with_relevant_rate": round(len(good) / len(ans), 4) if ans else 0.0,
        "correct_abstention_rate": round(abst_rate, 4),                      # want high
        "false_answer_rate": round(1 - abst_rate, 4) if neg else 0.0,        # unanswerable that passed the gate
        "balanced_accuracy": round((len(good) / len(ans) + abst_rate) / 2, 4) if ans and neg else 0.0,
    }


def sweep(probes: list[Probe], thresholds: list[float], coverages: list[float], use_vector: bool = True) -> list[dict]:
    return [gate_metrics(probes, t, c, use_vector) for t in thresholds for c in coverages]


def ceiling(probes: list[Probe], k: int = 5) -> float:
    """Share of answerable questions with a relevant chunk in the top k, ignoring the gate. No gate setting can
    beat this, so thresholds are judged relative to it."""
    ans = [p for p in probes if p.q.answerable]
    return round(sum(M.hit_at_k(p.ranked, p.relevant, k) for p in ans) / len(ans), 4) if ans else 0.0


def best_setting(rows: list[dict], reachable: float, min_fraction: float = 0.9) -> dict | None:
    """Highest balanced accuracy among settings that keep >= min_fraction of the REACHABLE answers (a gate that
    rejects most answerable questions is useless however well it abstains). Ties favour the lower threshold,
    then the lower coverage requirement, i.e. the more permissive gate."""
    ok = [r for r in rows if r["answerable_pass_with_relevant_rate"] >= min_fraction * reachable]
    return max(ok, key=lambda r: (r["balanced_accuracy"], -r["threshold"], -r["coverage"])) if ok else None


def failures(probes: list[Probe], k: int = 5) -> list[dict]:
    """Answerable questions with no relevant chunk in the top k, for error analysis."""
    return [{"id": p.q.id, "question": p.q.question, "top_docs": p.ranked_docs[:k], "expected": list(p.q.expected_docs),
             "n_relevant": len(p.relevant)}
            for p in probes if p.q.answerable and not M.hit_at_k(p.ranked, p.relevant, k)]
