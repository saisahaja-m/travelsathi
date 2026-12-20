"""Phase 5 tests. Synthetic corpus for mechanics + the real KB for a regression check.
Embeddings use the download-free stand-in, so these test the PIPELINE, not MiniLM quality."""
import pathlib
import shutil

import numpy as np
import pytest

from app.rag.bm25 import BM25, tokenize
from app.rag.chunker import chunk_document
from app.rag.citations import citation_from_chunk, unique_citations
from app.rag.embeddings import HashEmbedder
from app.rag.ingestion import build_index
from app.rag.models import DocumentMeta, LoadedDocument, Page, RetrievedChunk
from app.rag.reranker import LexicalReranker, NoopReranker
from app.rag.retriever import Filters, Retriever, normalize_query
from app.rag.vector_store import FaissStore, IndexMismatchError

E = HashEmbedder()


def meta(doc_id, category, status="uncertain", **kw):
    return DocumentMeta(doc_id=doc_id, title=f"Title {doc_id}", category=category, organization="Org",
                        url=f"https://example.org/{doc_id}", status=status, **kw)


CORPUS = [
    ("d-refund", "refunds", "uncertain",
     "Cancellation charge for confirmed tickets is a flat amount deducted when the ticket is cancelled "
     "more than forty-eight hours before departure of the train."),
    ("d-luggage", "luggage", "uncertain",
     "Free luggage allowance depends on the class of travel. Excess baggage is charged at a higher rate "
     "and must be booked at the parcel office."),
    ("d-amenity", "amenities", "uncertain",
     "Waiting rooms and cloak rooms are available at major stations for passengers holding valid tickets."),
    ("d-old", "refunds", "historical",
     "Old rule: clerkage of fifteen rupees applied to the cancellation of unreserved tickets before the revision."),
    ("d-rights", "passenger_rights", "uncertain",
     "Complaints can be lodged through the RailMadad portal or the 139 helpline for station and train issues."),
    ("d-dup", "refunds", "uncertain",
     "Cancellation charge for confirmed tickets is a flat amount deducted when the ticket is cancelled "
     "more than forty-eight hours before departure of the train!"),
]


@pytest.fixture(scope="module")
def store() -> FaissStore:
    st = FaissStore(E.name, E.dim)
    for doc_id, cat, status, text in CORPUS:
        ch = chunk_document(LoadedDocument(meta(doc_id, cat, status), [Page(1, "Page 1", text)]), 1000, 0)
        st.add(ch, E.encode([c.text for c in ch]))
    return st


def retr(store, **kw):
    base = dict(similarity_threshold=0.0, min_coverage=0.0, top_k=3)
    base.update(kw)
    return Retriever(store, E, **base)


def ids(res):
    return [c.chunk.doc_id for c in res.chunks]


# ------------------------------------------------------------ query normalisation
def test_normalize_query_whitespace_and_abbreviation_expansion():
    assert normalize_query("  cancel   my\n ticket ") == "cancel my ticket"
    out = normalize_query("Refund for WL ticket under TDR")
    assert out.startswith("Refund for WL ticket under TDR (") and "waiting list" in out and "ticket deposit receipt" in out
    assert normalize_query("Will it be cancelled") == "Will it be cancelled"  # no false expansion


# ------------------------------------------------------------ 11/13. semantic (vector) retrieval
def test_vector_retrieval_ranks_relevant_first(store):
    res = retr(store, mode="vector").retrieve("what is the cancellation charge for a confirmed ticket")
    assert ids(res)[0] in ("d-refund", "d-dup") and res.mode == "vector"


def test_scores_are_cosine_similarity_not_distance(store):
    r = retr(store, mode="vector")
    q = CORPUS[1][3]  # identical to the luggage chunk
    res = r.retrieve(q)
    assert ids(res)[0] == "d-luggage" and res.chunks[0].vector_score == pytest.approx(1.0, abs=1e-4)
    assert all(-1.0 <= c.vector_score <= 1.0 for c in res.chunks)


# ------------------------------------------------------------ 14. BM25
def test_bm25_ranks_rare_term_and_ignores_stopwords():
    b = BM25(["the quick brown fox", "railmadad complaint portal helpline", "the the the the"])
    assert b.search("RailMadad", 3)[0][0] == 1
    assert b.search("the", 3) == []  # stopword-only query has no signal
    assert tokenize("Cancelled tickets refunded") == ["cancel", "ticket", "refund"]
    assert tokenize("tickets") == tokenize("ticket")  # light stemming


def test_bm25_mode_finds_exact_term(store):
    res = retr(store, mode="bm25").retrieve("RailMadad")
    assert ids(res)[0] == "d-rights" and res.chunks[0].bm25_score > 0


def test_bm25_idf_prefers_rare_terms():
    b = BM25(["ticket ticket ticket", "ticket tatkal", "ticket refund", "ticket baggage"])
    assert b.idf("tatkal") > b.idf("ticket") and b.idf("neverseen") >= b.idf("tatkal")


# ------------------------------------------------------------ 15. hybrid fusion (exact arithmetic)
def test_rrf_fusion_math(store):
    r = retr(store, mode="hybrid", fusion="rrf", rrf_k=60)
    q = E.encode(["x"])[0]
    fused = {c.index: c.fused_score for c in r._fuse(q, [0, 1, 2], [(2, 9.0), (3, 8.0)])}
    assert fused[2] == pytest.approx(1 / 63 + 1 / 61)   # vector rank 3 + bm25 rank 1
    assert fused[0] == pytest.approx(1 / 61) and fused[3] == pytest.approx(1 / 62)
    assert max(fused, key=fused.get) == 2               # agreement of both lists wins


def test_weighted_fusion_math(store):
    r = retr(store, mode="hybrid", fusion="weighted", alpha=0.6)
    q = E.encode([CORPUS[0][3]])[0]
    out = {c.index: c.fused_score for c in r._fuse(q, [0, 1], [(1, 10.0), (4, 5.0)])}
    # bm25 min-max: idx1 -> 1.0, idx4 -> 0.0 ; vector min-max over idx0/idx1: idx0 -> 1.0 (identical text), idx1 -> 0.0
    assert out[1] == pytest.approx(0.6 * 0.0 + 0.4 * 1.0)
    assert out[0] == pytest.approx(0.6 * 1.0)
    assert out[4] == pytest.approx(0.0)


def test_hybrid_returns_results_from_both_retrievers(store):
    res = retr(store, mode="hybrid", top_k=6).retrieve("RailMadad complaint luggage allowance")
    assert {"d-rights", "d-luggage"} <= set(ids(res))


# ------------------------------------------------------------ 16. reranking
def _rc(store, idx, fused):
    return RetrievedChunk(store.chunks[idx], idx, vector_score=0.5, fused_score=fused)


def test_lexical_reranker_promotes_exact_phrase_match(store):
    bm = BM25([c.text for c in store.chunks])
    cands = [_rc(store, 2, 0.030), _rc(store, 0, 0.016)]  # vague match ranked first by fusion
    out = LexicalReranker(bm).rerank("cancellation charge for confirmed tickets", cands)
    assert out[0].chunk.doc_id == "d-refund" and out[0].coverage > out[1].coverage


def test_noop_reranker_preserves_order(store):
    cands = [_rc(store, 2, 0.03), _rc(store, 0, 0.02)]
    assert [c.index for c in NoopReranker().rerank("q", cands)] == [2, 0]


# ------------------------------------------------------------ 17. relevance gate
def test_relevance_gate_accepts_on_topic_and_rejects_off_topic(store):
    r = retr(store, similarity_threshold=0.12, min_coverage=0.3)
    ok = r.retrieve("What is the luggage allowance and excess baggage charge?")
    assert ok.sufficient and ok.reason == "sufficient evidence"
    bad = r.retrieve("Explain quantum cryptography and blockchain mining")
    assert not bad.sufficient and "coverage" in bad.reason


def test_gate_explains_failure_and_bm25_mode_ignores_cosine(store):
    r = retr(store, similarity_threshold=0.99, min_coverage=0.1, mode="vector")
    res = r.retrieve("waiting rooms at stations")
    assert not res.sufficient and "cosine" in res.reason
    r2 = retr(store, similarity_threshold=0.99, min_coverage=0.1, mode="bm25")
    assert r2.retrieve("waiting rooms at stations").sufficient


def test_empty_index_and_empty_query(store):
    empty = FaissStore(E.name, E.dim)
    res = Retriever(empty, E).retrieve("refund")
    assert not res.sufficient and res.reason == "index is empty"
    res2 = retr(store).retrieve("the of and")
    assert not res2.sufficient and res2.chunks == []


# ------------------------------------------------------------ metadata filtering / versions / dedupe
def test_historical_documents_excluded_by_default_and_includable(store):
    q = "clerkage of fifteen rupees unreserved tickets"
    assert "d-old" not in ids(retr(store, top_k=6).retrieve(q))
    assert "d-old" in ids(retr(store, top_k=6, include_historical=True).retrieve(q))


def test_category_and_doc_filters(store):
    r = retr(store, top_k=6)
    res = r.retrieve("tickets", Filters(categories=frozenset({"luggage"})))
    assert set(ids(res)) == {"d-luggage"}
    res = r.retrieve("tickets stations", Filters(doc_ids=frozenset({"d-amenity"})))
    assert set(ids(res)) == {"d-amenity"}


def test_near_duplicate_chunks_removed_better_ranked_kept(store):
    res = retr(store, top_k=6).retrieve("cancellation charge confirmed tickets forty-eight hours")
    got = [i for i in ids(res) if i in ("d-refund", "d-dup")]
    assert len(got) == 1  # the two near-identical chunks collapse to one


# ------------------------------------------------------------ 18. citation mapping
def test_citations_come_only_from_chunk_metadata(store):
    res = retr(store).retrieve("RailMadad complaint helpline")
    top = res.chunks[0].chunk
    c = citation_from_chunk(top)
    assert (c.doc_id, c.title, c.url, c.organization, c.status) == (
        "d-rights", "Title d-rights", "https://example.org/d-rights", "Org", "uncertain")
    assert c.page == 1 and c.locator == "Page 1"


def test_unique_citations_dedupes_same_page():
    st = FaissStore(E.name, E.dim)
    ch = chunk_document(LoadedDocument(meta("d1", "refunds"), [Page(2, "Page 2", "Alpha rule. " * 60)]), 120, 0)
    assert len(ch) > 1
    assert len(unique_citations(ch)) == 1


# ------------------------------------------------------------ safety
def test_embedder_or_dimension_mismatch_refused(store):
    class Other:
        name, dim = "other-model", 384
        def encode(self, t): return np.zeros((len(t), 384), dtype=np.float32)
    with pytest.raises(IndexMismatchError):
        Retriever(store, Other())


def test_retrieval_is_deterministic(store):
    r = retr(store, top_k=4)
    a = [(c.chunk.chunk_id, round(c.rerank_score, 9)) for c in r.retrieve("refund cancellation").chunks]
    b = [(c.chunk.chunk_id, round(c.rerank_score, 9)) for c in r.retrieve("refund cancellation").chunks]
    assert a == b


# ------------------------------------------------------------ real knowledge base regression
DATA = pathlib.Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def real_retriever(tmp_path_factory):
    if not (DATA / "manifest.json").exists() or not any((DATA / "raw").rglob("*.pdf")):
        pytest.skip("knowledge base not present")
    tmp = tmp_path_factory.mktemp("kb")
    shutil.copytree(DATA / "raw", tmp / "raw")
    shutil.copy(DATA / "manifest.json", tmp / "manifest.json")
    build_index(tmp, E, 800, 120)
    st = FaissStore.load(tmp / "index", expected_model=E.name)
    # thresholds calibrated for the stand-in embedder only (cosine is not meaningful for it)
    return Retriever(st, E, similarity_threshold=0.0, min_coverage=0.3, top_k=5)


@pytest.mark.parametrize("question,expected_docs", [
    ("What is the cancellation charge for a confirmed ticket?",
     {"irctc-refund-cancellation-rules", "rb-cc-65-2015-refund-rules"}),
    ("How do I get a refund from an IRCTC agent RSP?", {"irctc-rsp-refund-process"}),
    ("How can I complain using RailMadad helpline 139?", {"ir-citizen-charter-2025-26-pp503-506"}),
    ("Are wheelchairs and reserved berths available for persons with disabilities?",
     {"ir-passenger-amenities-2025-26-pp499-500", "ir-citizen-charter-2025-26-pp503-506"}),
    ("What compensation is payable for railway accidents?", {"railways-act-1989"}),
    ("What is a retiring room?", {"ir-website-print-eticket-pnr-retiring-room"}),
])
def test_real_kb_expected_document_in_top5(real_retriever, question, expected_docs):
    res = real_retriever.retrieve(question)
    assert res.sufficient, res.reason
    assert expected_docs & {c.chunk.doc_id for c in res.chunks}


@pytest.mark.parametrize("question", [
    "What is the capital of France?", "How do I bake a chocolate cake?", "Explain machine learning algorithms",
])
def test_real_kb_off_topic_is_insufficient(real_retriever, question):
    assert not real_retriever.retrieve(question).sufficient


@pytest.mark.parametrize("group", [
    ["cancel", "cancelled", "cancelling", "cancellation", "cancellations"],
    ["reserve", "reserved", "reservation", "reservations"],
    ["charge", "charged", "charges"],
    ["refund", "refunds", "refunded"],
    ["ticket", "tickets"], ["passenger", "passengers"], ["luggage"], ["station", "stations"],
])
def test_stemmer_conflates_domain_word_forms(group):
    assert len({tokenize(w)[0] for w in group}) == 1, group


def test_stemmer_does_not_over_merge_distinct_words():
    assert tokenize("station")[0] != tokenize("state")[0]
    assert tokenize("rac")[0] == "rac" and tokenize("tdr")[0] == "tdr" and tokenize("12951")[0] == "12951"
