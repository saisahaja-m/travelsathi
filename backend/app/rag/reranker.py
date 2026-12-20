"""Pluggable reranking. Default is a free, local, deterministic lexical reranker.

A cross-encoder can later implement the same `Reranker` protocol; nothing else changes.
"""
from __future__ import annotations

from typing import Protocol

from app.rag.bm25 import BM25, tokenize
from app.rag.models import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class NoopReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        for c in candidates:
            c.rerank_score = c.fused_score
        return list(candidates)


class LexicalReranker:
    """score = 0.5 * coverage + 0.3 * phrase + 0.2 * fused_norm

    coverage   IDF-weighted share of query terms present in the chunk (rare terms count more)
    phrase     share of consecutive query-term pairs that appear consecutively in the chunk
    fused_norm first-stage fused score divided by the best fused score in the pool

    It rewards chunks that contain the specific terms and phrases asked about, which fixes the
    typical embedding failure of ranking a vaguely related chunk above the exact rule.
    """

    W_COVERAGE, W_PHRASE, W_FUSED = 0.5, 0.3, 0.2

    def __init__(self, bm25: BM25) -> None:
        self.bm25 = bm25

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        q = tokenize(query)
        bigrams = set(zip(q, q[1:]))
        best = max((c.fused_score for c in candidates), default=0.0) or 1.0
        for c in candidates:
            doc = self.bm25.doc_tokens[c.index]
            c.coverage = self.bm25.coverage(q, c.index)
            if bigrams:
                present = set(zip(doc, doc[1:]))
                phrase = len(bigrams & present) / len(bigrams)
            else:
                phrase = c.coverage
            c.rerank_score = (
                self.W_COVERAGE * c.coverage + self.W_PHRASE * phrase + self.W_FUSED * (c.fused_score / best)
            )
        return sorted(candidates, key=lambda c: (-c.rerank_score, c.index))
