import asyncio
import math
from pathlib import Path

import pytest

from app.evaluation import metrics as M
from app.evaluation import runner as R
from app.evaluation.dataset import Question, load_questions, validate_labels
from app.evaluation.generation import AnswerRecord, run_generation, score_generation
from app.providers.base import ProviderTransientError
from app.providers.fallback import FallbackProvider
from app.rag.generator import Generator
from tests.mocks import ScriptedLLM
from tests.test_chat_service import make_retriever

run = asyncio.run
close = lambda a, b: math.isclose(a, b, abs_tol=1e-9)  # noqa: E731


# ------------------------------------------------------------------ metrics, hand-computed
def test_precision_recall_hit_mrr_hand_examples():
    ranked, rel = ["a", "b", "c", "d", "e"], {"b", "e", "z"}
    assert close(M.precision_at_k(ranked, rel, 1), 0.0) and close(M.precision_at_k(ranked, rel, 2), 0.5)
    assert close(M.precision_at_k(ranked, rel, 5), 2 / 5)
    assert close(M.precision_at_k(["a"], {"a"}, 5), 1 / 5)          # fewer returned than k still divides by k
    assert close(M.recall_at_k(ranked, rel, 2), 1 / 3) and close(M.recall_at_k(ranked, rel, 5), 2 / 3)
    assert M.hit_at_k(ranked, rel, 1) == 0.0 and M.hit_at_k(ranked, rel, 2) == 1.0
    assert close(M.reciprocal_rank(ranked, rel), 1 / 2) and M.reciprocal_rank(["x"], rel) == 0.0
    assert M.recall_at_k(ranked, set(), 5) == 0.0 and M.precision_at_k(ranked, rel, 0) == 0.0
    assert M.summarize([{"m": 1.0}, {"m": 0.0}]) == {"m": 0.5} and M.summarize([]) == {}


# ------------------------------------------------------------------ dataset + label validation
def q(**kw):
    base = dict(id="x", question="?", answerable=True, expected_docs=("d-refund",), evidence="forty-eight")
    base.update(kw)
    return Question(**base)


def test_label_validation_catches_rotten_labels():
    chunks = make_retriever().store.chunks
    assert validate_labels([q(evidence="flat amount")], chunks).ok
    bad = validate_labels([
        q(id="a", evidence="text that is nowhere"), q(id="b", expected_docs=("nope",)), q(id="c", evidence=""),
        q(id="d", answerable=False, absent="luggage"),        # 'luggage' IS in the corpus -> not provably unanswerable
        q(id="e", answerable=False, absent=""),
        q(id="f", answerable=False, absent="zebra crossing")], chunks)
    ids = " ".join(bad.problems)
    assert not bad.ok and all(f"{i}:" in ids for i in "abcde") and "f:" not in ids


def test_load_questions_rejects_duplicates_and_missing_fields(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"id":"1","question":"a","answerable":false,"absent":"x"}\n{"id":"1","question":"b","answerable":false,"absent":"x"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(p)
    p.write_text('{"id":"1","answerable":false}\n')
    with pytest.raises(ValueError, match="missing field"):
        load_questions(p)


# ------------------------------------------------------------------ runner on the synthetic corpus
QS = [q(id="r1", question="cancellation charge flat amount confirmed ticket", evidence="flat amount"),
      q(id="l1", question="free luggage allowance class of travel", expected_docs=("d-lug",), evidence="Free luggage allowance"),
      q(id="n1", question="quantum cryptography blockchain mining", answerable=False, absent="zzz", expected_docs=())]


def test_probe_ranks_relevant_chunk_first_and_restores_retriever_state():
    r = make_retriever()
    before = (r.threshold, r.min_coverage, r.mode, r.fusion)
    probes = R.probe(r, QS, mode="bm25")
    assert (r.threshold, r.min_coverage, r.mode, r.fusion) == before                 # state restored
    m = R.ranking_metrics(probes)
    assert m["n_answerable"] == 2 and m["hit@1"] == 1.0 and m["mrr"] == 1.0 and m["doc_hit@1"] == 1.0
    assert R.failures(probes) == [] and R.ceiling(probes) == 1.0


def test_probe_restores_state_even_if_retrieval_raises():
    r = make_retriever()
    r.retrieve = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    before = (r.threshold, r.min_coverage, r.mode)
    with pytest.raises(RuntimeError):
        R.probe(r, QS, mode="vector")
    assert (r.threshold, r.min_coverage, r.mode) == before


def test_failures_lists_questions_with_no_relevant_chunk():
    r = make_retriever()
    bad = [q(id="m", question="free luggage allowance class of travel", evidence="phrase that exists nowhere")]
    # a label with an empty relevant set can never be "hit": it is reported as a failure, not silently passed
    assert [f["id"] for f in R.failures(R.probe(r, bad))] == ["m"]
    # and a correctly labelled question whose relevant chunk is simply not retrieved is a failure too
    miss = [q(id="k", question="free luggage allowance class of travel", evidence="flat amount")]
    assert [f["id"] for f in R.failures(R.probe(r, miss, k=1))] == ["k"]


def test_gate_metrics_threshold_math():
    r = make_retriever()
    probes = R.probe(r, QS)
    open_ = R.gate_metrics(probes, -1.0, 0.0)
    assert open_["answerable_pass_rate"] == 1.0 and open_["correct_abstention_rate"] == 0.0 and open_["false_answer_rate"] == 1.0
    shut = R.gate_metrics(probes, 2.0, 0.0)                                           # cosine can never exceed 1
    assert shut["answerable_pass_rate"] == 0.0 and shut["correct_abstention_rate"] == 1.0 and shut["balanced_accuracy"] == 0.5
    p = {x.q.id: x for x in probes}
    assert R.gate_open(p["r1"], p["r1"].top_vec, p["r1"].top_cov) and not R.gate_open(p["r1"], p["r1"].top_vec + 1e-6, 0.0)
    assert R.gate_open(p["r1"], 99.0, 0.0, use_vector=False)                          # bm25-only mode ignores the cosine
    assert not R.gate_open(p["r1"], 99.0, 0.0, use_vector=True)                       # ...but vector/hybrid mode enforces it


def test_best_setting_prefers_balanced_accuracy_but_never_a_useless_gate():
    rows = [dict(threshold=0.1, coverage=0.0, answerable_pass_with_relevant_rate=0.8, balanced_accuracy=0.6),
            dict(threshold=0.2, coverage=0.0, answerable_pass_with_relevant_rate=0.75, balanced_accuracy=0.85),
            dict(threshold=0.9, coverage=0.0, answerable_pass_with_relevant_rate=0.05, balanced_accuracy=0.95)]  # abstains on everything
    assert R.best_setting(rows, reachable=0.8)["threshold"] == 0.2   # 0.9 rejected: it answers almost nothing
    assert R.best_setting(rows, reachable=1.0) is None               # nothing keeps 90% of an unreachable ceiling


# ------------------------------------------------------------------ answer-level checks
def gen_with(llm):
    return Generator(llm, 512, 6000, 4)


def test_generation_scoring_end_to_end_with_mock_llm():
    r = make_retriever()
    answerable = [QS[0], QS[1]]
    llm = ScriptedLLM(generate_text="A flat amount applies [S1].")
    recs = run(run_generation(gen_with(llm), r, answerable))
    s = score_generation(recs, answerable)
    assert s["n_answerable"] == 2 and s["answerable_abstained_rate"] == 0.0 and s["answered_with_valid_citation_rate"] == 1.0
    assert s["answered_invalid_marker_rate"] == 0.0 and s["unanswerable_abstained_rate"] is None
    assert recs[0].cited_docs and recs[0].retrieval_sufficient


def test_generation_detects_bad_citations_over_refusal_and_hallucination():
    r = make_retriever()
    s = score_generation(run(run_generation(gen_with(ScriptedLLM(generate_text="Sure. See [S9].")), r, [QS[0]])), [QS[0]])
    assert s["answered_invalid_marker_rate"] == 1.0 and s["answered_with_valid_citation_rate"] == 0.0
    s = score_generation(run(run_generation(gen_with(ScriptedLLM(generate_text="INSUFFICIENT_CONTEXT")), r, [QS[0]])), [QS[0]])
    assert s["answerable_abstained_rate"] == 1.0                                       # over-refusal is visible
    # an unanswerable question that reaches the model and gets a confident answer = hallucination risk
    r.threshold, r.min_coverage = -1.0, 0.0
    s = score_generation(run(run_generation(gen_with(ScriptedLLM(generate_text="It is 5 euros [S1].")), r, [QS[2]])), [QS[2]])
    assert s["unanswerable_answered_rate"] == 1.0 and s["unanswerable_abstained_rate"] == 0.0


def test_generation_run_survives_provider_outage_and_reports_it():
    class Down(ScriptedLLM):
        async def generate(self, *a):
            raise ProviderTransientError("down")
    llm = FallbackProvider([Down()], max_retries=0, sleep=lambda d: asyncio.sleep(0))
    recs = run(run_generation(gen_with(llm), make_retriever(), [QS[0], QS[1]]))
    s = score_generation(recs, [QS[0], QS[1]])
    assert [x.error for x in recs] == ["provider_unavailable"] * 2 and s["n_errors"] == 2 and s["n_answerable"] == 0


# ------------------------------------------------------------------ the SHIPPED dataset against the real knowledge base
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def real_chunks():
    from app.rag.embeddings import HashEmbedder
    from app.rag.vector_store import FaissStore
    idx = DATA / "index"
    if not (idx / "index_meta.json").exists():
        if not (DATA / "manifest.json").exists():
            pytest.skip("knowledge base not present")
        from app.rag.ingestion import build_index
        build_index(DATA, HashEmbedder(), 800, 120)
    return FaissStore.load(idx).chunks


def test_shipped_dataset_labels_hold_for_the_real_knowledge_base(real_chunks):
    qs = load_questions(DATA / "eval" / "questions.jsonl")
    rep = validate_labels(qs, real_chunks)
    assert rep.ok, rep.problems
    assert sum(x.answerable for x in qs) >= 40 and sum(not x.answerable for x in qs) >= 8
    assert {x.topic for x in qs if x.answerable} >= {"refunds", "passenger_rights", "amenities", "reservation", "travel_rules"}
