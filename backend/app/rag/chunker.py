"""Sentence-aware chunking with overlap, page tracking and clause gluing.

Chunks never cross a page/section boundary, so every chunk has an exact citation locator.
Sentences that begin with a qualifier ("Provided that", "However", "Except", ...) are glued
to the preceding sentence so a rule and its exception stay in the same chunk when possible.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict

from app.rag.models import Chunk, LoadedDocument

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[0-9•\-*])")
_ABBREV = {"rs", "no", "dr", "mr", "mrs", "ms", "sr", "jr", "etc", "viz", "approx", "para",
           "sub", "ref", "dt", "st", "vs", "sl", "amt", "fig", "art", "cl", "sec"}
_QUALIFIER = re.compile(
    r"^\(?(provided|however|except|exception|subject to|unless|notwithstanding|"
    r"nevertheless|otherwise|note|explanation|but)\b",
    re.I,
)


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def _split_sentences(paragraph: str) -> list[str]:
    parts = _SPLIT.split(paragraph)
    merged: list[str] = []
    for part in parts:
        if merged:
            last_token = re.findall(r"[A-Za-z]+", merged[-1].split()[-1])
            if last_token and last_token[-1].lower() in _ABBREV and merged[-1].rstrip().endswith("."):
                merged[-1] = f"{merged[-1]} {part}"
                continue
        merged.append(part)
    return merged


def _atoms(text: str) -> list[tuple[str, bool]]:
    """Return (atom_text, starts_paragraph). Qualifier sentences are glued to the previous atom."""
    atoms: list[tuple[str, bool]] = []
    for para in re.split(r"\n\s*\n", text):
        first = True
        for line in para.split("\n"):  # list items stay separate lines
            line = line.strip()
            if not line:
                continue
            for sent in _split_sentences(line):
                if atoms and not first and _QUALIFIER.match(sent):
                    prev, pb = atoms[-1]
                    atoms[-1] = (f"{prev} {sent}", pb)
                else:
                    atoms.append((sent, first))
                first = False
    return atoms


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Fallback for a single atom longer than chunk_size: split on words."""
    words, out, cur = text.split(), [], []
    length = 0
    for w in words:
        if length + len(w) + 1 > size and cur:
            out.append(" ".join(cur))
            tail: list[str] = []
            n = 0
            for tw in reversed(cur):
                if n + len(tw) + 1 > overlap:
                    break
                tail.insert(0, tw)
                n += len(tw) + 1
            cur, length = tail, n
        cur.append(w)
        length += len(w) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    pieces: list[tuple[str, bool]] = []
    for atom, para_start in _atoms(text):
        if len(atom) > chunk_size:
            pieces.extend((s, para_start and i == 0) for i, s in enumerate(_hard_split(atom, chunk_size, overlap)))
        else:
            pieces.append((atom, para_start))

    def join(items: list[tuple[str, bool]]) -> str:
        out = ""
        for i, (t, ps) in enumerate(items):
            out += t if i == 0 else (("\n" if ps else " ") + t)
        return out

    chunks: list[str] = []
    current: list[tuple[str, bool]] = []
    emitted_new = False  # whether `current` holds anything beyond the overlap seed
    for piece in pieces:
        if current and len(join(current + [piece])) > chunk_size:
            if emitted_new:
                chunks.append(join(current))
            # seed the next chunk with trailing atoms totalling <= overlap
            seed: list[tuple[str, bool]] = []
            total = 0
            for t, ps in reversed(current):
                if total + len(t) + 1 > overlap:
                    break
                seed.insert(0, (t, ps))
                total += len(t) + 1
            current = seed if len(join(seed + [piece])) <= chunk_size else []
            emitted_new = False
        current.append(piece)
        emitted_new = True
    if current and emitted_new:
        chunks.append(join(current))
    return chunks


def chunk_document(doc: LoadedDocument, chunk_size: int, overlap: int) -> list[Chunk]:
    doc_meta = asdict(doc.meta)
    chunks: list[Chunk] = []
    position = 0
    for page in doc.pages:
        if not page.text.strip():
            continue
        for i, text in enumerate(chunk_text(page.text, chunk_size, overlap)):
            locator = f"p{page.number}" if page.number is not None else f"s{position}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.meta.doc_id}:{locator}:{i}",
                    doc_id=doc.meta.doc_id,
                    text=text,
                    page=page.number,
                    page_label=page.label,
                    position=position,
                    content_hash=content_hash(text),
                    doc=doc_meta,
                )
            )
            position += 1
    return chunks
