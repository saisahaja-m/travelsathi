"""Plain data models shared by the ingestion and retrieval code."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VALID_CATEGORIES = {
    "reservation",
    "refunds",
    "luggage",
    "passenger_rights",
    "amenities",
    "travel_rules",
}
# current_verified: confirmed in force; historical: superseded; uncertain: not verified.
VALID_STATUSES = {"current_verified", "historical", "uncertain"}
NOT_SHOWN = "not shown"


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    title: str
    category: str
    organization: str
    url: str
    publication_date: str = NOT_SHOWN
    effective_date: str = NOT_SHOWN
    verified_date: str = NOT_SHOWN
    version: str = NOT_SHOWN
    status: str = "uncertain"

    def validate(self) -> None:
        for name in ("doc_id", "title", "category", "organization", "url"):
            if not getattr(self, name).strip():
                raise ValueError(f"missing required field '{name}'")
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"invalid category '{self.category}' (expected one of {sorted(VALID_CATEGORIES)})"
            )
        if self.status not in VALID_STATUSES:
            raise ValueError(f"invalid status '{self.status}'")


@dataclass
class Page:
    """A PDF page (number set) or a section of a pasted web document (number None)."""

    number: int | None
    label: str  # "Page 3" or a section heading
    text: str


@dataclass
class LoadedDocument:
    meta: DocumentMeta
    pages: list[Page]
    source_file: str = ""
    needs_ocr: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    page: int | None
    page_label: str
    position: int  # order within the document
    content_hash: str
    doc: dict  # copy of DocumentMeta fields, used for citations

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    index: int  # row in the vector store / BM25 index
    vector_score: float = 0.0  # cosine similarity (always computed, even for BM25-only hits)
    bm25_score: float = 0.0
    fused_score: float = 0.0
    coverage: float = 0.0  # IDF-weighted query-term coverage, 0..1
    rerank_score: float = 0.0
