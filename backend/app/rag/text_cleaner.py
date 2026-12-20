"""Text cleaning. Conservative by design: never drop policy content, only layout noise."""
from __future__ import annotations

import re
import unicodedata

from app.rag.models import Page

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_LIST_ITEM = re.compile(r"^\s*(?:[-•*▪●]|\(?[0-9ivxlcdmIVXLCDM]{1,4}[\).]|\(?[a-zA-Z][\).])\s+")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]+")
_DEVANAGARI_DIGITS = {0x0966 + i: ord(str(i)) for i in range(10)}
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.I)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    # re-join words hyphenated across a line break ("cancel-\nlation"), lowercase continuation only
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned: list[str] = []
    for para in paragraphs:
        out: list[str] = []
        for line in (l.strip() for l in para.split("\n")):
            if not line:
                continue
            # hard-wrapped PDF line: join unless the line starts a list item
            if out and not _LIST_ITEM.match(line):
                out[-1] = f"{out[-1]} {line}"
            else:
                out.append(line)
        if out:
            cleaned.append("\n".join(out))
    return "\n\n".join(cleaned).strip()


_PAGE_MARKER = re.compile(r"\bpage\s*\d+(\s*(of|/)\s*\d+)?\b", re.I)


def _line_key(line: str) -> str:
    """Exact (case-insensitive) key. Digits are treated as variable ONLY on page-number-style
    lines, so numbered clauses such as 'Clause 4 ...' are never mistaken for running headers."""
    s = line.strip().lower()
    if _PAGE_NUMBER_LINE.match(s) or _PAGE_MARKER.search(s):
        return re.sub(r"\d+", "#", s)
    return s


def remove_repeated_lines(pages: list[Page], edge_lines: int = 2) -> tuple[list[Page], list[str]]:
    """Remove running headers/footers: short lines at page edges repeated on most pages.

    Only the first/last `edge_lines` lines of each page are considered, so body text is safe.
    Pages with a purely numeric footer ("3", "Page 3 of 10") lose that line too.
    """
    if len(pages) < 3:
        return pages, []
    counts: dict[str, int] = {}
    for p in pages:
        lines = [l for l in p.text.splitlines() if l.strip()]
        edge = lines[:edge_lines] + lines[-edge_lines:]
        for key in {_line_key(l) for l in edge if len(l.strip()) <= 100}:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(3, int(0.6 * len(pages)))
    repeated = {k for k, c in counts.items() if c >= threshold}

    removed: set[str] = set()
    out: list[Page] = []
    for p in pages:
        lines = p.text.splitlines()
        non_empty = [i for i, l in enumerate(lines) if l.strip()]
        edge_idx = set(non_empty[:edge_lines] + non_empty[-edge_lines:])
        kept = []
        for i, l in enumerate(lines):
            if i in edge_idx and l.strip() and (
                _line_key(l) in repeated or _PAGE_NUMBER_LINE.match(l)
            ):
                removed.add(l.strip())
                continue
            kept.append(l)
        out.append(Page(p.number, p.label, "\n".join(kept)))
    return out, sorted(removed)


def strip_non_english_lines(text: str) -> str:
    """The knowledge base is English-only: drop lines written mostly in another script
    (e.g. a Hindi running header on an English page). Lines with <3 letters are kept."""
    from app.rag.document_loader import non_latin_ratio

    keep = []
    for line in text.splitlines():
        letters = sum(c.isalpha() for c in line)
        if letters >= 3 and non_latin_ratio(line) > 0.5:
            continue
        # Stray glyphs in English lines are OCR misreads: map Devanagari digits to ASCII,
        # then drop any remaining Devanagari characters.
        line = line.translate(_DEVANAGARI_DIGITS)
        line = _DEVANAGARI.sub("", line)
        keep.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())
    return "\n".join(keep)


def clean_pages(pages: list[Page]) -> tuple[list[Page], list[str]]:
    pages, removed = remove_repeated_lines(pages)
    return [
        Page(p.number, p.label, normalize_text(strip_non_english_lines(p.text))) for p in pages
    ], removed
