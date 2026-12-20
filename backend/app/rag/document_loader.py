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
MIN_OCR_CONFIDENCE = 60.0  # OCR pages below this are dropped (and reported), never indexed
OCR_GAIN_RATIO = 1.5  # prefer OCR text if it is this many times longer than the text layer
MAX_NON_LATIN_RATIO = 0.3  # pages mostly in another script (e.g. Hindi) are skipped: KB is English


def parse_page_spec(spec: str | None) -> set[int] | None:
    """'7,12-13' -> {7, 12, 13}. None/'' means all pages."""
    if not spec or not str(spec).strip():
        return None
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def non_latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ord(c) > 0x024F) / len(letters)


def load_pdf(
    path: Path,
    meta: DocumentMeta,
    include_pages: set[int] | None = None,
    ocr_pages: dict[int, dict] | None = None,
) -> LoadedDocument:
    """Extract text per page. Pages with no text layer use OCR sidecar text when provided.

    Real PDF page numbers are always kept so citations match the file.
    """
    pages: list[Page] = []
    warnings: list[str] = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            if include_pages is not None and i not in include_pages:
                continue
            text = page.get_text("text") or ""
            o = ocr_pages.get(i) if ocr_pages else None
            # Use OCR when the text layer is empty, or when OCR recovered clearly more text
            # (pages whose text is drawn as vector shapes expose only a fragment).
            if o and (
                len(text.strip()) < MIN_CHARS_PER_PAGE
                or len(o.get("text", "").strip()) > OCR_GAIN_RATIO * len(text.strip())
            ):
                if o.get("mean_confidence", 0) < MIN_OCR_CONFIDENCE:
                    if len(text.strip()) < MIN_CHARS_PER_PAGE:
                        warnings.append(f"page {i}: skipped, OCR confidence {o.get('mean_confidence')} too low")
                        continue
                else:
                    text = o.get("text", "")
                    warnings.append(f"page {i}: text from OCR (confidence {o.get('mean_confidence')}); verify numbers")
            if not text.strip():
                warnings.append(f"page {i}: no extractable text")
            elif non_latin_ratio(text) > MAX_NON_LATIN_RATIO:
                warnings.append(f"page {i}: skipped, mostly non-English script")
                continue
            pages.append(Page(number=i, label=f"Page {i}", text=text))
    total = sum(len(p.text.strip()) for p in pages)
    needs_ocr = (not pages) or (total / len(pages)) < MIN_CHARS_PER_PAGE
    return LoadedDocument(
        meta=meta, pages=pages, source_file=str(path), needs_ocr=needs_ocr, warnings=warnings
    )


def load_ocr_sidecar(pdf_path: Path) -> dict[int, dict] | None:
    side = pdf_path.with_suffix(pdf_path.suffix + ".ocr.json")
    if not side.exists():
        return None
    data = json.loads(side.read_text(encoding="utf-8"))
    return {int(p["page"]): p for p in data.get("pages", [])}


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
