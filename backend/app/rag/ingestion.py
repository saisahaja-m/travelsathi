"""End-to-end ingestion: discover -> load -> clean -> chunk -> embed -> FAISS -> report."""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.rag.chunker import chunk_document
from app.rag.document_loader import (
    load_manifest,
    load_ocr_sidecar,
    load_pdf,
    parse_page_spec,
    load_text_source,
    meta_from_dict,
)
from app.rag.embeddings import Embedder
from app.rag.models import Chunk, LoadedDocument
from app.rag.text_cleaner import clean_pages
from app.rag.vector_store import FaissStore

logger = logging.getLogger(__name__)
TEXT_SUFFIXES = {".txt", ".md"}


@dataclass
class IngestionReport:
    embedding_model: str = ""
    dim: int = 0
    chunk_size: int = 0
    chunk_overlap: int = 0
    documents_loaded: int = 0
    pages: int = 0
    chunks_created: int = 0
    chunks_indexed: int = 0
    duplicates_removed: int = 0
    index_version: str = ""
    seconds: float = 0.0
    failed: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    per_document: list[dict] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def discover_documents(raw_dir: Path, manifest_path: Path, report: IngestionReport) -> list[LoadedDocument]:
    docs: list[LoadedDocument] = []
    manifest_files: set[Path] = set()

    for entry in load_manifest(manifest_path):
        rel = entry.get("file", "")
        path = raw_dir / rel
        manifest_files.add(path.resolve())
        try:
            meta = meta_from_dict(entry)
            if not path.is_file():
                raise FileNotFoundError(f"file not found: {rel}")
            docs.append(
                load_pdf(path, meta, parse_page_spec(entry.get("pages")), load_ocr_sidecar(path))
            )
        except Exception as exc:  # report and continue with other documents
            report.failed.append({"file": rel or "<manifest entry>", "reason": str(exc)})

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.resolve() in manifest_files:
            continue
        rel = str(path.relative_to(raw_dir))
        if path.suffix.lower() in TEXT_SUFFIXES:
            loaded, errors = load_text_source(path)
            docs.extend(loaded)
            report.failed.extend({"file": rel, "reason": e} for e in errors)
        elif path.suffix.lower() == ".pdf":
            report.skipped.append(
                {"file": rel, "reason": "PDF has no manifest entry (metadata is never guessed)"}
            )
    return docs


def build_index(
    data_dir: Path,
    embedder: Embedder,
    chunk_size: int,
    chunk_overlap: int,
    index_dir: Path | None = None,
) -> IngestionReport:
    start = time.perf_counter()
    raw_dir = data_dir / "raw"
    index_dir = index_dir or data_dir / "index"
    report = IngestionReport(
        embedding_model=embedder.name, dim=embedder.dim,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
    )
    raw_dir.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    all_chunks: list[Chunk] = []
    for doc in discover_documents(raw_dir, data_dir / "manifest.json", report):
        if doc.meta.doc_id in seen_ids:
            report.failed.append({"file": doc.source_file, "reason": f"duplicate doc_id {doc.meta.doc_id}"})
            continue
        seen_ids.add(doc.meta.doc_id)
        if doc.needs_ocr:
            report.failed.append(
                {"file": doc.source_file, "reason": "scanned PDF: no text layer, OCR required"}
            )
            continue
        for w in doc.warnings:
            report.warnings.append({"doc_id": doc.meta.doc_id, "warning": w})
        doc.pages, removed = clean_pages(doc.pages)
        chunks = chunk_document(doc, chunk_size, chunk_overlap)
        if not chunks:
            report.failed.append({"file": doc.source_file, "reason": "no text after cleaning"})
            continue
        report.documents_loaded += 1
        report.pages += len(doc.pages)
        report.chunks_created += len(chunks)
        report.per_document.append(
            {"doc_id": doc.meta.doc_id, "pages": len(doc.pages), "chunks": len(chunks),
             "headers_footers_removed": removed, "status": doc.meta.status}
        )
        all_chunks.extend(chunks)

    store = FaissStore(embedder.name, embedder.dim)
    if all_chunks:
        vectors = embedder.encode([c.text for c in all_chunks])
        added, dupes = store.add(all_chunks, vectors)
        report.chunks_indexed, report.duplicates_removed = added, dupes

    # Build in a temp dir then swap, so a failed rebuild never destroys a good index.
    tmp = index_dir.with_name(index_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    store.save(tmp)
    report.index_version = store.index_version
    report.seconds = round(time.perf_counter() - start, 2)
    (tmp / "ingestion_report.json").write_text(report.to_json(), encoding="utf-8")
    if index_dir.exists():
        shutil.rmtree(index_dir)
    tmp.rename(index_dir)
    logger.info("Indexed %d chunks from %d documents", report.chunks_indexed, report.documents_loaded)
    return report
