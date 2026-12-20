"""Answer-level checks: citation validity and abstention correctness.

These need an LLM, so they are OPT-IN (`scripts.evaluate --generate`) and rate-limited for free quotas.
Everything is measured on the same GeneratedAnswer objects the app produces, so the evaluation exercises the
production code path (context building, INSUFFICIENT_CONTEXT handling, citation validation).

Metrics (per question, then averaged):
  answerable questions:   abstained (want 0), has_valid_citation (want 1), invalid_marker (want 0),
                          cites_expected_doc (want 1)
  unanswerable questions: abstained (want 1)   -> this includes the retrieval gate AND the model's own refusal
`cites_expected_doc` only checks that the answer cites a document that really contains the evidence; it does
NOT prove every sentence is supported. Faithfulness of the wording needs human review of `answers.jsonl`.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass

from app.core.exceptions import ProviderUnavailableError
from app.evaluation.dataset import Question
from app.rag.generator import Generator
from app.rag.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class AnswerRecord:
    id: str
    question: str
    answerable: bool
    abstained: bool
    retrieval_sufficient: bool
    abstain_reason: str | None
    text: str
    cited_docs: list[str]
    invalid_markers: list[str]
    uncited: bool
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


async def run_generation(generator: Generator, retriever: Retriever, questions: list[Question],
                         delay_s: float = 0.0, limit: int | None = None) -> list[AnswerRecord]:
    out: list[AnswerRecord] = []
    for i, q in enumerate(questions[:limit] if limit else questions):
        if i and delay_s:
            await asyncio.sleep(delay_s)
        retrieval = await asyncio.to_thread(retriever.retrieve, q.question)
        try:
            ans = await generator.answer(q.question, retrieval)
        except ProviderUnavailableError as exc:
            logger.warning("%s: provider unavailable (%s)", q.id, exc.message)
            out.append(AnswerRecord(q.id, q.question, q.answerable, False, retrieval.sufficient, None, "", [], [], False,
                                    error="provider_unavailable"))
            continue
        out.append(AnswerRecord(q.id, q.question, q.answerable, ans.abstained, retrieval.sufficient, ans.abstain_reason,
                                ans.text, sorted({c.doc_id for c in ans.citations}), list(ans.invalid_markers), ans.uncited))
    return out


def score_generation(records: list[AnswerRecord], questions: list[Question]) -> dict:
    qmap = {q.id: q for q in questions}
    ok = [r for r in records if r.error is None]
    ans = [r for r in ok if r.answerable]
    neg = [r for r in ok if not r.answerable]

    def rate(items: list, pred) -> float | None:
        return round(sum(1 for x in items if pred(x)) / len(items), 4) if items else None

    answered = [r for r in ans if not r.abstained]
    return {
        "n_answerable": len(ans), "n_unanswerable": len(neg), "n_errors": len(records) - len(ok),
        "answerable_abstained_rate": rate(ans, lambda r: r.abstained),                       # want 0 (over-refusal)
        "answered_with_valid_citation_rate": rate(answered, lambda r: bool(r.cited_docs)),   # want 1
        "answered_invalid_marker_rate": rate(answered, lambda r: bool(r.invalid_markers)),   # want 0
        "answered_uncited_rate": rate(answered, lambda r: r.uncited),                        # want 0
        "answered_cites_expected_doc_rate": rate(
            answered, lambda r: bool(set(r.cited_docs) & set(qmap[r.id].expected_docs))),    # want 1
        "unanswerable_abstained_rate": rate(neg, lambda r: r.abstained),                     # want 1
        "unanswerable_answered_rate": rate(neg, lambda r: not r.abstained),                  # want 0 (hallucination risk)
    }
