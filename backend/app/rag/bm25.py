"""Small, dependency-free BM25 (Okapi) with a light tokenizer/stemmer.

BM25 scores are unbounded and corpus-dependent, so they are never compared directly with cosine
similarity; hybrid fusion uses rank-based (RRF) or min-max-normalised scores (see retriever.py).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Sequence

_STOP = {
    "the", "a", "an", "of", "to", "and", "or", "is", "are", "was", "were", "be", "been", "in", "on",
    "for", "by", "with", "as", "at", "it", "its", "this", "that", "these", "those", "from", "if",
    "can", "could", "i", "my", "me", "we", "you", "your", "what", "how", "do", "does", "did",
    "will", "would", "should", "which", "who", "whom", "when", "where", "why", "there", "any",
    "about", "than", "then", "so", "not", "no", "have", "has", "had", "am", "into", "also", "tell",
}


_SUFFIXES = ("ations", "ation", "ings", "ing", "edly", "ed", "es", "s")


def _stem(tok: str) -> str:
    """Tiny suffix stemmer: cancel/cancelled/cancelling/cancellation -> 'cancel',
    reserve/reserved/reservation -> 'reserv', charge/charged/charges -> 'charg'."""
    if tok.isdigit() or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        tok = tok[:-3] + "y"
    else:
        for suf in _SUFFIXES:
            if tok.endswith(suf) and not tok.endswith("ss") and len(tok) - len(suf) >= 3:
                tok = tok[: -len(suf)]
                break
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]
    if len(tok) > 4 and tok[-1] == tok[-2] and tok[-1] not in "aeiouss":
        tok = tok[:-1]  # cancell -> cancel, runn -> run
    return tok


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in toks if t not in _STOP]


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n = len(documents)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter[str] = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.df = df
        self._idf_cache: dict[str, float] = {}

    def idf(self, term: str) -> float:
        """Okapi idf with +1 inside the log (always positive). Unseen terms get the maximum."""
        if term not in self._idf_cache:
            d = self.df.get(term, 0)
            self._idf_cache[term] = math.log(1 + (self.n - d + 0.5) / (d + 0.5))
        return self._idf_cache[term]

    def score(self, q_tokens: list[str], idx: int) -> float:
        if not self.avgdl:
            return 0.0
        tf, dl, s = self.tf[idx], self.doc_len[idx], 0.0
        for t in set(q_tokens):
            f = tf.get(t, 0)
            if f:
                s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int, allow: Callable[[int], bool] | None = None) -> list[tuple[int, float]]:
        q = tokenize(query)
        if not q or not self.n:
            return []
        scored = [(i, self.score(q, i)) for i in range(self.n) if allow is None or allow(i)]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))  # deterministic tie-break
        return scored[:k]

    def coverage(self, q_tokens: list[str], idx: int) -> float:
        """IDF-weighted fraction of distinct query terms present in document idx (0..1).
        Terms absent from the whole corpus carry maximum weight, so out-of-KB queries score low."""
        terms = set(q_tokens)
        total = sum(self.idf(t) for t in terms)
        if total == 0:
            return 0.0
        present = sum(self.idf(t) for t in terms if self.tf[idx].get(t))
        return present / total
