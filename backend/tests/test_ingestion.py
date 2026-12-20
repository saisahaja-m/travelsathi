"""Phase 3 tests. All text is synthetic test fixture content, not real railway policy."""
import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from app.rag.chunker import chunk_document, chunk_text, content_hash
from app.rag.document_loader import load_pdf, meta_from_dict, parse_source_text
from app.rag.embeddings import HASH_MODEL_NAME, HashEmbedder, get_embedder
from app.rag.ingestion import build_index
from app.rag.models import DocumentMeta, LoadedDocument, Page
from app.rag.text_cleaner import normalize_text, remove_repeated_lines
from app.rag.vector_store import FaissStore, IndexMismatchError

META = dict(doc_id="t-001", title="Test Doc", category="refunds", organization="Test Org",
            url="https://example.org/t")


def make_pdf(path: Path, pages: list[str], header: str | None = None, footer: bool = False):
    doc = pymupdf.open()
    for i, body in enumerate(pages, start=1):
        page = doc.new_page()
        if header:
            page.insert_text((50, 40), header)
        if body:
            page.insert_textbox(pymupdf.Rect(50, 80, 540, 760), body, fontsize=11)
        if footer:
            page.insert_text((280, 820), f"Page {i} of {len(pages)}")
    doc.save(path)
    doc.close()


# ------------------------------------------------------------ extraction
def test_pdf_extraction_pages_and_metadata(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p, ["First page text about alpha rules " * 3, "Second page about beta rules " * 3])
    doc = load_pdf(p, DocumentMeta(**META))
    assert [pg.number for pg in doc.pages] == [1, 2]
    assert "alpha" in doc.pages[0].text and "beta" in doc.pages[1].text
    assert not doc.needs_ocr and doc.meta.doc_id == "t-001"


def test_scanned_pdf_flagged_for_ocr(tmp_path):
    p = tmp_path / "scan.pdf"
    make_pdf(p, ["", "", ""])
    doc = load_pdf(p, DocumentMeta(**META))
    assert doc.needs_ocr and len(doc.warnings) == 3


def test_meta_validation_rejects_bad_category():
    with pytest.raises(ValueError):
        meta_from_dict({**META, "category": "recipes"})
    with pytest.raises(ValueError):
        meta_from_dict({**META, "url": ""})


# ------------------------------------------------------------ text source format
SRC = """=== SOURCE START ===
doc_id: web-001
title: Sample Page
category: refunds (reservation / refunds / luggage)
organization: Test Org
url: https://example.org/page
publication_date: not shown
date_copied: 2026-12-20
=== TEXT ===
OVERVIEW
Alpha rule applies to everyone.

DETAILS:
Beta rule applies only on weekdays.
=== SOURCE END ===
=== SOURCE START ===
doc_id: web-002
title: Broken
category: nonsense
organization: X
url: https://example.org/x
=== TEXT ===
body
=== SOURCE END ===
"""


def test_text_source_parsing_and_error_reporting():
    docs, errors = parse_source_text(SRC)
    assert len(docs) == 1 and len(errors) == 1 and "web-002" in errors[0]
    d = docs[0]
    assert d.meta.category == "refunds"           # template hint stripped
    assert d.meta.status == "uncertain"          # never assumed verified
    assert d.meta.verified_date == "2026-12-20"
    assert [p.label for p in d.pages] == ["OVERVIEW", "DETAILS"]
    assert all(p.number is None for p in d.pages)


# ------------------------------------------------------------ cleaning
def test_normalize_text_unicode_whitespace_hyphenation():
    raw = "Can\u00a0cancel\u200b  the tick-\net  before\r\ndeparture.\n\n\n\n(a) first item\n(b) second item"
    out = normalize_text(raw)
    assert "ticket" in out and "\u00a0" not in out and "\u200b" not in out
    assert "Can cancel" in out
    assert "(a) first item\n(b) second item" in out  # list structure preserved


def test_repeated_header_footer_removed_but_body_kept():
    pages = [Page(i, f"Page {i}", f"MINISTRY OF TESTING\nBody text unique {i}.\nMore body {i}.\nPage {i} of 5")
             for i in range(1, 6)]
    cleaned, removed = remove_repeated_lines(pages)
    for p in cleaned:
        assert "MINISTRY" not in p.text and "of 5" not in p.text
        assert "Body text unique" in p.text and "More body" in p.text
    assert "MINISTRY OF TESTING" in removed


def test_short_documents_not_stripped():
    pages = [Page(1, "Page 1", "HEADER\nbody"), Page(2, "Page 2", "HEADER\nbody2")]
    out, removed = remove_repeated_lines(pages)
    assert removed == [] and out == pages


# ------------------------------------------------------------ chunking
def test_chunk_size_overlap_and_coverage():
    sentences = [f"Sentence number {i} states a distinct fact about topic {i}." for i in range(40)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=300, overlap=80)
    assert len(chunks) > 3 and all(len(c) <= 300 for c in chunks)
    joined = " ".join(chunks)
    assert all(s in joined for s in sentences)           # nothing lost
    assert any(chunks[i].split(".")[-2].strip() in chunks[i + 1] for i in range(len(chunks) - 1))  # overlap


def test_exception_clause_stays_with_rule():
    text = ("Filler sentence one is here. Filler sentence two is here. "
            "The fee is refundable. Provided that the request is made early. "
            "Another unrelated sentence follows here.")
    chunks = chunk_text(text, chunk_size=75, overlap=0)
    for c in chunks:
        if "Provided that" in c:
            assert "The fee is refundable." in c


def test_abbreviation_not_split():
    chunks = chunk_text("A charge of Rs. 120 applies. Next sentence is here.", 40, 0)
    assert any("Rs. 120" in c for c in chunks)


def test_oversized_sentence_hard_split():
    chunks = chunk_text("word " * 200, chunk_size=100, overlap=20)
    assert len(chunks) > 5 and all(len(c) <= 100 for c in chunks)


def test_chunk_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_text("x y z", 50, 50)


def test_metadata_and_page_tracking_preserved():
    doc = LoadedDocument(
        meta=DocumentMeta(**META, publication_date="2020-01-01", status="historical"),
        pages=[Page(1, "Page 1", "Alpha fact one. Alpha fact two."), Page(2, "Page 2", "Beta fact.")],
    )
    chunks = chunk_document(doc, 500, 50)
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[1].doc["title"] == "Test Doc" and chunks[1].doc["status"] == "historical"
    assert chunks[0].doc["publication_date"] == "2020-01-01"
    assert len({c.chunk_id for c in chunks}) == 2


# ------------------------------------------------------------ embeddings + FAISS
def test_hash_embedder_deterministic_normalised():
    e = HashEmbedder()
    a, b = e.encode(["refund of ticket"]), e.encode(["refund of ticket"])
    assert np.array_equal(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-5 and a.shape == (1, e.dim)


def _store_with(texts):
    e = HashEmbedder()
    doc = LoadedDocument(DocumentMeta(**META), [Page(i + 1, f"Page {i+1}", t) for i, t in enumerate(texts)])
    chunks = chunk_document(doc, 500, 0)
    s = FaissStore(e.name, e.dim)
    s.add(chunks, e.encode([c.text for c in chunks]))
    return s, e


def test_semantic_retrieval_ranks_relevant_first():
    s, e = _store_with([
        "Luggage allowance: passengers may carry free baggage up to a fixed weight limit.",
        "Refund of cancelled tickets is processed to the original payment account.",
        "Waiting rooms are available at major stations for passengers with tickets.",
    ])
    hits = s.search(e.encode(["how is a ticket refund processed"])[0], k=3)
    assert hits[0].chunk.page == 2 and hits[0].score > hits[1].score


def test_metadata_filter_applied():
    s, e = _store_with(["Refund text about money.", "Refund text about tickets."])
    hits = s.search(e.encode(["refund"])[0], k=5, filter_fn=lambda c: c.page == 2)
    assert [h.chunk.page for h in hits] == [2]


def test_duplicate_detection():
    e = HashEmbedder()
    doc = LoadedDocument(DocumentMeta(**META), [Page(1, "P1", "Same text."), Page(2, "P2", "same   TEXT.")])
    chunks = chunk_document(doc, 500, 0)
    s = FaissStore(e.name, e.dim)
    added, dupes = s.add(chunks, e.encode([c.text for c in chunks]))
    assert (added, dupes) == (1, 1) and len(s) == 1
    assert content_hash("A  b") == content_hash("a B")


def test_save_load_roundtrip_and_incremental_update(tmp_path):
    s, e = _store_with(["Alpha refund rule.", "Beta luggage rule."])
    s.save(tmp_path)
    loaded = FaissStore.load(tmp_path, expected_model=e.name)
    assert len(loaded) == 2 and loaded.index_version == s.index_version
    extra = chunk_document(LoadedDocument(DocumentMeta(**{**META, "doc_id": "t-002"}),
                                          [Page(1, "P1", "Gamma amenity rule.")]), 500, 0)
    assert loaded.add(extra, e.encode([c.text for c in extra])) == (1, 0)
    assert loaded.index_version != s.index_version and len(loaded) == 3


def test_model_or_dimension_mismatch_refused(tmp_path):
    s, e = _store_with(["Alpha."])
    s.save(tmp_path)
    with pytest.raises(IndexMismatchError):
        FaissStore.load(tmp_path, expected_model="some/other-model")
    with pytest.raises(IndexMismatchError):
        s.search(np.zeros(384, dtype=np.float32), 1)
    with pytest.raises(IndexMismatchError):
        s.add(chunk_document(LoadedDocument(DocumentMeta(**META), [Page(1, "P", "X y z.")]), 500, 0),
              np.zeros((1, 384), dtype=np.float32))


def test_get_embedder_dispatch():
    assert get_embedder(HASH_MODEL_NAME).name == HASH_MODEL_NAME


# ------------------------------------------------------------ end to end
def test_build_index_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    (raw / "refunds").mkdir(parents=True)
    make_pdf(raw / "refunds" / "good.pdf",
             [f"Policy page {i}. Refund conditions are described here for case {i}." * 4 for i in range(1, 4)],
             header="TEST HEADER", footer=True)
    make_pdf(raw / "refunds" / "scan.pdf", ["", ""])
    make_pdf(raw / "refunds" / "unlisted.pdf", ["Some text that has no manifest entry. " * 5])
    (raw / "web.txt").write_text(SRC, encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": [
        {**META, "file": "refunds/good.pdf", "status": "current_verified"},
        {**META, "doc_id": "t-scan", "file": "refunds/scan.pdf"},
        {**META, "doc_id": "t-missing", "file": "refunds/missing.pdf"},
    ]}))

    report = build_index(tmp_path, HashEmbedder(), chunk_size=300, chunk_overlap=50)

    assert report.documents_loaded == 2                       # good.pdf + web-001
    reasons = " | ".join(f["reason"] for f in report.failed)
    assert "OCR required" in reasons and "file not found" in reasons and "nonsense" in reasons
    assert any("unlisted.pdf" == s["file"].split("/")[-1] for s in report.skipped)
    good = next(d for d in report.per_document if d["doc_id"] == "t-001")
    assert "TEST HEADER" in good["headers_footers_removed"] and good["status"] == "current_verified"

    store = FaissStore.load(tmp_path / "index", expected_model=HASH_MODEL_NAME)
    assert len(store) == report.chunks_indexed > 0
    assert (tmp_path / "index" / "ingestion_report.json").exists()
    assert not (tmp_path / "index.tmp").exists()
    assert all("TEST HEADER" not in c.text for c in store.chunks)
    pages = {c.page for c in store.chunks if c.doc_id == "t-001"}
    assert pages == {1, 2, 3}
    hits = store.search(HashEmbedder().encode(["Alpha rule everyone"])[0], k=1)
    assert hits[0].chunk.doc_id == "web-001" and hits[0].chunk.page is None


def test_rebuild_replaces_index_atomically(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "w.txt").write_text(SRC)
    r1 = build_index(tmp_path, HashEmbedder(), 300, 50)
    r2 = build_index(tmp_path, HashEmbedder(), 300, 50)
    assert r1.index_version == r2.index_version             # deterministic rebuild


def test_numbered_body_lines_at_page_edges_not_removed():
    pages = [Page(i, f"Page {i}", f"Clause {i} applies to all passengers.\nDetail line {i}.") for i in range(1, 6)]
    out, removed = remove_repeated_lines(pages)
    assert removed == [] and all(f"Clause {p.number}" in p.text for p in out)


# ------------------------------------------------------------ page ranges, OCR sidecar, language
from app.rag.document_loader import load_ocr_sidecar, non_latin_ratio, parse_page_spec


def test_parse_page_spec():
    assert parse_page_spec("7,12-13") == {7, 12, 13}
    assert parse_page_spec(None) is None and parse_page_spec("") is None


def test_include_pages_keeps_real_page_numbers(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p, [f"Page body number {i} with enough text to count. " * 3 for i in range(1, 6)])
    doc = load_pdf(p, DocumentMeta(**META), include_pages={2, 4})
    assert [pg.number for pg in doc.pages] == [2, 4]


def test_ocr_sidecar_used_for_scanned_pages_and_low_confidence_dropped(tmp_path):
    p = tmp_path / "scan.pdf"
    make_pdf(p, ["", "", ""])
    ocr = {
        1: {"page": 1, "text": "Scanned refund rule text that is long enough to keep.", "mean_confidence": 91},
        2: {"page": 2, "text": "garbage garbage garbage garbage garbage garbage", "mean_confidence": 35},
        3: {"page": 3, "text": "Another scanned page with sufficient legible text here.", "mean_confidence": 88},
    }
    doc = load_pdf(p, DocumentMeta(**META), ocr_pages=ocr)
    assert [pg.number for pg in doc.pages] == [1, 3] and not doc.needs_ocr
    assert any("page 2: skipped, OCR confidence" in w for w in doc.warnings)
    assert any("verify numbers" in w for w in doc.warnings)


def test_non_english_pages_skipped():
    assert non_latin_ratio("यह एक परीक्षण वाक्य है") > 0.9 and non_latin_ratio("plain english") == 0
    from app.rag.document_loader import load_pdf as lp  # noqa: F401
    ocr_text = {1: {"page": 1, "text": "यह रेल नियमों का हिंदी संस्करण है और इसमें बहुत सा पाठ है", "mean_confidence": 90}}
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        pdf = pathlib.Path(d) / "h.pdf"
        make_pdf(pdf, [""])
        doc = lp(pdf, DocumentMeta(**META), ocr_pages=ocr_text)
        assert doc.pages == [] and doc.needs_ocr
        assert any("non-English" in w for w in doc.warnings)


def test_sidecar_discovery_and_manifest_pages_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pdf = raw / "m.pdf"
    make_pdf(pdf, ["Included page two text. " * 6, "Excluded page text. " * 6, "Included page three. " * 6])
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": [{**META, "file": "m.pdf", "pages": "1,3"}]}))
    rep = build_index(tmp_path, HashEmbedder(), 300, 50)
    store = FaissStore.load(tmp_path / "index")
    assert {c.page for c in store.chunks} == {1, 3}
    (raw / "m.pdf.ocr.json").write_text(json.dumps({"pages": [{"page": 1, "text": "x", "mean_confidence": 99}]}))
    assert load_ocr_sidecar(pdf)[1]["mean_confidence"] == 99


def test_ocr_preferred_when_text_layer_is_a_fragment(tmp_path):
    p = tmp_path / "frag.pdf"
    make_pdf(p, ["Short fragment only here now. And a bit more text to pass the minimum."])
    full = "Full table content recovered by OCR. " * 12
    doc = load_pdf(p, DocumentMeta(**META), ocr_pages={1: {"page": 1, "text": full, "mean_confidence": 90}})
    assert doc.pages[0].text == full
    # Equal-length OCR must NOT replace a good text layer
    doc2 = load_pdf(p, DocumentMeta(**META),
                    ocr_pages={1: {"page": 1, "text": "Short fragment only here now.", "mean_confidence": 99}})
    assert "Short fragment only here now. And a bit more" in doc2.pages[0].text


def test_non_english_header_lines_stripped_but_english_kept():
    from app.rag.text_cleaner import strip_non_english_lines
    text = "[भाग 1-खण्ड 3(i)] भारत का राजपत्र: असाधारण\nNo refund shall be granted after four hours.\nRs. 60"
    out = strip_non_english_lines(text)
    assert "भारत" not in out and "four hours" in out and "Rs. 60" in out


def test_stray_devanagari_glyphs_in_english_lines_cleaned():
    from app.rag.text_cleaner import strip_non_english_lines
    out = strip_non_english_lines("(०) “clerkage” means a charge.\nfiled within तार time limits\nVARY (Vikram आधी)")
    assert "(0)" in out and "time limits" in out
    assert not any(0x0900 <= ord(c) <= 0x097F for c in out)
