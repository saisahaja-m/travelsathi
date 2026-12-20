"""Persistent FAISS store + chunk metadata.

Index type: IndexFlatIP over L2-normalised vectors => score is cosine similarity in [-1, 1].
Exact search is used because the corpus is small; no approximation error to reason about.

On disk (directory):
    index.faiss       FAISS index
    chunks.jsonl      one Chunk per line, row i == FAISS vector i
    index_meta.json   embedding model, dim, metric, counts, index_version, created_at
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

from app.rag.models import Chunk

SCHEMA_VERSION = 1
METRIC = "inner_product_on_normalized_vectors"


class IndexMismatchError(RuntimeError):
    """Index was built with a different embedding model/dimension than requested."""


@dataclass
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity


class FaissStore:
    def __init__(self, embedding_model: str, dim: int) -> None:
        self.embedding_model = embedding_model
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
        self._hashes: set[str] = set()

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------ writing
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> tuple[int, int]:
        """Add chunks, skipping duplicates by content hash. Returns (added, duplicates)."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length differ")
        if vectors.size and vectors.shape[1] != self.dim:
            raise IndexMismatchError(
                f"vector dim {vectors.shape[1]} != index dim {self.dim}"
            )
        keep: list[int] = []
        dupes = 0
        for i, c in enumerate(chunks):
            if c.content_hash in self._hashes:
                dupes += 1
                continue
            self._hashes.add(c.content_hash)
            keep.append(i)
        if keep:
            self.index.add(np.ascontiguousarray(vectors[keep], dtype=np.float32))
            self.chunks.extend(chunks[i] for i in keep)
        return len(keep), dupes

    @property
    def index_version(self) -> str:
        h = hashlib.sha256(self.embedding_model.encode())
        for c in self.chunks:
            h.update(c.content_hash.encode())
        return h.hexdigest()[:12]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        meta = {
            "schema_version": SCHEMA_VERSION,
            "embedding_model": self.embedding_model,
            "dim": self.dim,
            "metric": METRIC,
            "n_chunks": len(self.chunks),
            "index_version": self.index_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (directory / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------ reading
    @classmethod
    def load(cls, directory: Path, expected_model: str | None = None) -> "FaissStore":
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        if expected_model is not None and meta["embedding_model"] != expected_model:
            raise IndexMismatchError(
                f"index built with '{meta['embedding_model']}' but '{expected_model}' requested; "
                "rebuild the index (python -m scripts.build_index)"
            )
        store = cls(meta["embedding_model"], meta["dim"])
        store.index = faiss.read_index(str(directory / "index.faiss"))
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            store.chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        if store.index.d != store.dim or store.index.ntotal != len(store.chunks):
            raise IndexMismatchError("index files are inconsistent (dimension or row count)")
        store._hashes = {c.content_hash for c in store.chunks}
        return store

    def cosine(self, query_vec: np.ndarray, idx: int) -> float:
        """Cosine similarity between the query and stored vector `idx` (flat index => exact)."""
        return float(np.dot(np.asarray(query_vec, dtype=np.float32).ravel(), self.index.reconstruct(int(idx))))

    def search(
        self,
        query_vec: np.ndarray,
        k: int,
        filter_fn: Callable[[Chunk], bool] | None = None,
    ) -> list[SearchHit]:
        """Top-k by cosine similarity, optionally restricted by a metadata predicate."""
        n = len(self.chunks)
        if n == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        if q.shape[1] != self.dim:
            raise IndexMismatchError(f"query dim {q.shape[1]} != index dim {self.dim}")
        fetch = min(n, k if filter_fn is None else k * 4)
        while True:
            scores, ids = self.index.search(q, fetch)
            hits = [
                SearchHit(self.chunks[i], float(s))
                for s, i in zip(scores[0], ids[0])
                if i >= 0 and (filter_fn is None or filter_fn(self.chunks[i]))
            ]
            if len(hits) >= k or fetch >= n:
                return hits[:k]
            fetch = min(n, fetch * 2)
