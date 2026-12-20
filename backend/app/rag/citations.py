"""Citations are built ONLY from stored chunk metadata, never from model output."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from app.rag.models import Chunk


@dataclass(frozen=True)
class Citation:
    doc_id: str
    title: str
    page: int | None  # real PDF page number; None for pasted-text sources
    locator: str  # "Page 7" or the section heading
    organization: str
    url: str
    publication_date: str
    effective_date: str
    version: str
    status: str  # current_verified | historical | uncertain

    def to_dict(self) -> dict:
        return asdict(self)


def citation_from_chunk(chunk: Chunk) -> Citation:
    d = chunk.doc
    return Citation(
        doc_id=chunk.doc_id, title=d["title"], page=chunk.page, locator=chunk.page_label,
        organization=d["organization"], url=d["url"], publication_date=d["publication_date"],
        effective_date=d["effective_date"], version=d["version"], status=d["status"],
    )


def unique_citations(chunks: list[Chunk]) -> list[Citation]:
    """One citation per (document, page/section), in first-seen order."""
    seen: set[tuple[str, str]] = set()
    out: list[Citation] = []
    for c in chunks:
        key = (c.doc_id, c.page_label)
        if key not in seen:
            seen.add(key)
            out.append(citation_from_chunk(c))
    return out
