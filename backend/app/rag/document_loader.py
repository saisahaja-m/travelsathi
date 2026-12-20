"""Load source documents: PDFs (via PyMuPDF + manifest) and pasted-text source files.

We never invent metadata. A PDF without a manifest entry is skipped, and a text
block with missing/invalid metadata is reported as failed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.rag.models import (
    NOT_SHOWN,
    VALID_CATEGORIES,
    DocumentMeta,
    LoadedDocument,
    Page,
)

MIN_CHARS_PER_PAGE = 30  # below this average the PDF is treated as scanned


class SourceFormatError(ValueError):
    pass


# ---------------------------------------------------------------- PDFs
def load_pdf(path: Path, meta: DocumentMeta) -> LoadedDocument:
    pages: list[Page] = []
    warnings: list[str] = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            if not text.strip():
                warnings.append(f"page {i}: no extractable text")
            pages.append(Page(number=i, label=f"Page {i}", text=text))
    total = sum(len(p.text.strip()) for p in pages)
    needs_ocr = bool(pages) and (total / len(pages)) < MIN_CHARS_PER_PAGE
    return LoadedDocument(
        meta=meta, pages=pages, source_file=str(path), needs_ocr=needs_ocr, warnings=warnings
    )


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("documents", []))


def meta_from_dict(d: dict) -> DocumentMeta:
    allowed = DocumentMeta.__dataclass_fields__.keys()
    meta = DocumentMeta(**{k: str(v) for k, v in d.items() if k in allowed})
    meta.validate()
    return meta


# ------------------------------------------------- pasted-text source files
_BLOCK = re.compile(
    r"=== SOURCE START ===\s*(.*?)\s*=== TEXT ===\s*(.*?)\s*=== SOURCE END ===", re.S
)
_FIELD_ALIASES = {"organisation": "organization", "circular_or_version": "version"}
_KNOWN = set(DocumentMeta.__dataclass_fields__) | {"date_copied", "date_verified"}


def _parse_header(header: str) -> dict:
    out: dict[str, str] = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        key = _FIELD_ALIASES.get(key, key)
        # drop trailing template hints such as "(reservation / refunds / ...)"
        value = re.sub(r"\s*\([^)]*\)\s*$", "", value.strip()) if key == "category" else value.strip()
        if key in _KNOWN:
            out[key] = value
    if "date_copied" in out and "verified_date" not in out:
        out["verified_date"] = out["date_copied"]
    out.pop("date_copied", None)
    out.pop("date_verified", None)
    return out


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith("."):
        return False
    if s.startswith("#"):
        return True
    letters = [c for c in s if c.isalpha()]
    return (len(letters) >= 3 and s.isupper()) or s.endswith(":")


def split_sections(text: str) -> list[Page]:
    sections: list[tuple[str, list[str]]] = []
    current_label, current_lines = "Section 1", []
    for line in text.splitlines():
        if _is_heading(line):
            if any(l.strip() for l in current_lines):
                sections.append((current_label, current_lines))
            current_label, current_lines = line.strip().lstrip("#").strip().rstrip(":"), []
        else:
            current_lines.append(line)
    if any(l.strip() for l in current_lines):
        sections.append((current_label, current_lines))
    return [Page(number=None, label=label, text="\n".join(lines)) for label, lines in sections]


def parse_source_text(raw: str, source_file: str = "") -> tuple[list[LoadedDocument], list[str]]:
    docs: list[LoadedDocument] = []
    errors: list[str] = []
    blocks = _BLOCK.findall(raw)
    if not blocks:
        errors.append("no '=== SOURCE START === ... === SOURCE END ===' blocks found")
    for header, body in blocks:
        fields = _parse_header(header)
        try:
            meta = DocumentMeta(**fields)
            meta.validate()
        except (TypeError, ValueError) as exc:
            errors.append(f"{fields.get('doc_id', '<no doc_id>')}: {exc}")
            continue
        pages = split_sections(body)
        if not pages:
            errors.append(f"{meta.doc_id}: empty text")
            continue
        docs.append(LoadedDocument(meta=meta, pages=pages, source_file=source_file))
    return docs, errors


def load_text_source(path: Path) -> tuple[list[LoadedDocument], list[str]]:
    return parse_source_text(path.read_text(encoding="utf-8"), source_file=str(path))
