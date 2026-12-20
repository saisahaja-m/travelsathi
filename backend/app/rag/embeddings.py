"""Embedding backends behind one interface.

* SentenceTransformerEmbedder - the real model (default all-MiniLM-L6-v2). Needs the model
  files from huggingface.co.
* HashEmbedder ("local-hash-v1") - a deterministic, download-free bag-of-words stand-in used
  for development/tests when the real model is unavailable. NOT for production quality.

Both return L2-normalised float32 vectors, so inner product == cosine similarity.
The same embedder (name + dim) must be used for indexing and querying; the vector store
enforces this.
"""
from __future__ import annotations

import re
import zlib
from typing import Protocol

import numpy as np

HASH_MODEL_NAME = "local-hash-v1"
_STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on", "for", "be", "by",
         "with", "as", "at", "it", "this", "that", "from", "if", "can", "i", "my", "what", "how",
         "do", "does", "will", "which", "who", "when"}


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.name = HASH_MODEL_NAME
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
            feats = [(t, 1.0) for t in toks] + [(f"{a}_{b}", 0.5) for a, b in zip(toks, toks[1:])]
            for tok, weight in feats:
                h = zlib.crc32(tok.encode())
                sign = 1.0 if zlib.crc32(tok.encode() + b"#") & 1 else -1.0
                out[row, h % self.dim] += sign * weight
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self._batch = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, batch_size=self._batch, normalize_embeddings=True, convert_to_numpy=True
        )
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))


def get_embedder(model_name: str) -> Embedder:
    if model_name == HASH_MODEL_NAME:
        return HashEmbedder()
    return SentenceTransformerEmbedder(model_name)
