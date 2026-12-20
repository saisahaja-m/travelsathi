"""Hybrid retriever: normalise -> embed -> vector search + BM25 -> fuse -> dedupe -> rerank -> gate.

Score handling (important for interviews):
  * FAISS IndexFlatIP over L2-normalised vectors returns COSINE SIMILARITY (higher = better),
    not a distance. Cosine is the only score compared with `similarity_threshold`.
  * BM25 scores are unbounded and corpus-specific; they are fused by RANK (RRF) or after
    min-max normalisation (weighted), never added raw to cosine.
  * The relevance gate asks two independent questions: is the best chunk semantically close
    (cosine >= similarity_threshold) AND does it actually contain the query's specific terms
    (IDF-weighted coverage >= min_coverage)? Failing either means "abstain".
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings
from app.rag.bm25 import BM25, tokenize
from app.rag.embeddings import Embedder
from app.rag.models import Chunk, RetrievedChunk
from app.rag.reranker import LexicalReranker, Reranker
from app.rag.vector_store import FaissStore, IndexMismatchError

# Abbreviations appear in the documents in long form; the expansion is APPENDED (original kept).
_ABBREVIATIONS = {
    "wl": "waiting list", "cnf": "confirmed", "rac": "reservation against cancellation",
    "tdr": "ticket deposit receipt", "pwd": "persons with disabilities divyangjan",
}
NEAR_DUPLICATE_JACCARD = 0.85


def normalize_query(query: str) -> str:
    q = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query)).strip()
    extra = [full for abbr, full in _ABBREVIATIONS.items() if re.search(rf"\b{abbr}\b", q, re.I)]
    return f"{q} ({'; '.join(extra)})" if extra else q


@dataclass(frozen=True)
class Filters:
    categories: frozenset[str] | None = None
    doc_ids: frozenset[str] | None = None
    exclude_statuses: frozenset[str] = frozenset({"historical"})  # superseded rules by default

    def matches(self, chunk: Chunk) -> bool:
        d = chunk.doc
        return (
            (self.categories is None or d["category"] in self.categories)
            and (self.doc_ids is None or chunk.doc_id in self.doc_ids)
            and d["status"] not in self.exclude_statuses
        )


@dataclass
class RetrievalResult:
    query: str
    normalized_query: str
    chunks: list[RetrievedChunk]
    sufficient: bool
    reason: str
    top_vector_score: float = 0.0
    top_coverage: float = 0.0
    mode: str = "hybrid"
    candidates_considered: int = 0


class Retriever:
    def __init__(
        self,
        store: FaissStore,
        embedder: Embedder,
        *,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        min_coverage: float = 0.25,
        mode: str = "hybrid",
        fusion: str = "rrf",
        alpha: float = 0.6,
        rrf_k: int = 60,
        candidate_pool: int = 20,
        include_historical: bool = False,
        reranker: Reranker | None = None,
    ) -> None:
        if store.embedding_model != embedder.name or store.dim != embedder.dim:
            raise IndexMismatchError(
                f"index uses '{store.embedding_model}' ({store.dim}d) but embedder is "
                f"'{embedder.name}' ({embedder.dim}d)"
            )
        self.store, self.embedder = store, embedder
        self.top_k, self.threshold, self.min_coverage = top_k, similarity_threshold, min_coverage
        self.mode, self.fusion, self.alpha, self.rrf_k = mode, fusion, alpha, rrf_k
        self.pool, self.include_historical = candidate_pool, include_historical
        self.bm25 = BM25([c.text for c in store.chunks])
        self._row = {c.chunk_id: i for i, c in enumerate(store.chunks)}
        self.reranker: Reranker = reranker or LexicalReranker(self.bm25)

    @classmethod
    def from_settings(cls, store: FaissStore, embedder: Embedder, s: Settings, **overrides) -> "Retriever":
        kw = dict(
            top_k=s.top_k, similarity_threshold=s.similarity_threshold, min_coverage=s.min_coverage,
            mode=s.retrieval_mode, fusion=s.fusion_method, alpha=s.hybrid_alpha, rrf_k=s.rrf_k,
            candidate_pool=s.candidate_pool, include_historical=s.include_historical,
        )
        kw.update(overrides)
        return cls(store, embedder, **kw)

    # ------------------------------------------------------------------ pipeline
    def retrieve(self, query: str, filters: Filters | None = None, top_k: int | None = None) -> RetrievalResult:
        k = top_k or self.top_k
        norm = normalize_query(query)
        empty = RetrievalResult(query, norm, [], False, "index is empty", mode=self.mode)
        if not len(self.store) or not tokenize(norm):
            return empty if not len(self.store) else RetrievalResult(
                query, norm, [], False, "query has no searchable terms", mode=self.mode)

        filters = filters or Filters(exclude_statuses=frozenset() if self.include_historical else frozenset({"historical"}))
        chunks = self.store.chunks
        allow = lambda i: filters.matches(chunks[i])  # noqa: E731

        qvec = self.embedder.encode([norm])[0]
        vec_ranked: list[int] = []
        if self.mode in ("vector", "hybrid"):
            hits = self.store.search(qvec, self.pool, filter_fn=filters.matches)
            vec_ranked = [self._row[h.chunk.chunk_id] for h in hits]
        bm_hits: list[tuple[int, float]] = []
        if self.mode in ("bm25", "hybrid"):
            bm_hits = self.bm25.search(norm, self.pool, allow)

        bm_scores = dict(bm_hits)
        candidates = self._fuse(qvec, vec_ranked, bm_hits)
        considered = len(candidates)
        candidates = self._dedupe(candidates)
        candidates = self.reranker.rerank(norm, candidates)[:k]
        for c in candidates:
            c.bm25_score = bm_scores.get(c.index, self.bm25.score(tokenize(norm), c.index))

        return self._gate(query, norm, candidates, considered)

    # ------------------------------------------------------------------ stages
    def _fuse(self, qvec: np.ndarray, vec_ranked: list[int], bm_hits: list[tuple[int, float]]) -> list[RetrievedChunk]:
        bm_rank = {i: r for r, (i, _) in enumerate(bm_hits, start=1)}
        vec_rank = {i: r for r, i in enumerate(vec_ranked, start=1)}
        ids = list(dict.fromkeys(vec_ranked + [i for i, _ in bm_hits]))
        cos = {i: self.store.cosine(qvec, i) for i in ids}  # exact cosine for every candidate

        if self.fusion == "weighted":
            def mm(vals: dict[int, float]) -> dict[int, float]:
                if not vals:
                    return {}
                lo, hi = min(vals.values()), max(vals.values())
                return {i: (1.0 if hi == lo else (v - lo) / (hi - lo)) for i, v in vals.items()}
            vn = mm({i: cos[i] for i in vec_ranked})
            bn = mm(dict(bm_hits))
            if self.mode == "vector":
                fused = {i: vn.get(i, 0.0) for i in ids}
            elif self.mode == "bm25":
                fused = {i: bn.get(i, 0.0) for i in ids}
            else:
                fused = {i: self.alpha * vn.get(i, 0.0) + (1 - self.alpha) * bn.get(i, 0.0) for i in ids}
        else:  # reciprocal rank fusion
            fused = {
                i: (1 / (self.rrf_k + vec_rank[i]) if i in vec_rank else 0.0)
                + (1 / (self.rrf_k + bm_rank[i]) if i in bm_rank else 0.0)
                for i in ids
            }
        out = [RetrievedChunk(self.store.chunks[i], i, vector_score=cos[i], fused_score=fused[i]) for i in ids]
        return sorted(out, key=lambda c: (-c.fused_score, c.index))[: self.pool]

    def _dedupe(self, cands: list[RetrievedChunk]) -> list[RetrievedChunk]:
        kept: list[RetrievedChunk] = []
        kept_sets: list[set[str]] = []
        for c in cands:  # already ordered best-first, so the better copy survives
            toks = set(self.bm25.doc_tokens[c.index])
            if any(
                toks and ks and len(toks & ks) / len(toks | ks) >= NEAR_DUPLICATE_JACCARD for ks in kept_sets
            ):
                continue
            kept.append(c)
            kept_sets.append(toks)
        return kept

    def _gate(self, query: str, norm: str, chunks: list[RetrievedChunk], considered: int) -> RetrievalResult:
        if not chunks:
            return RetrievalResult(query, norm, [], False, "no matching chunks", mode=self.mode,
                                   candidates_considered=considered)
        top_vec = max(c.vector_score for c in chunks)
        top_cov = max(c.coverage for c in chunks)
        problems = []
        if self.mode != "bm25" and top_vec < self.threshold:
            problems.append(f"best cosine {top_vec:.2f} < threshold {self.threshold:.2f}")
        if top_cov < self.min_coverage:
            problems.append(f"best query-term coverage {top_cov:.2f} < {self.min_coverage:.2f}")
        return RetrievalResult(
            query, norm, chunks, not problems, "; ".join(problems) or "sufficient evidence",
            top_vec, top_cov, self.mode, considered,
        )
