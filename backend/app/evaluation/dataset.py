"""Labelled evaluation questions.

Ground truth is defined against the indexed chunks, and each label is VERIFIABLE:
  * answerable question  -> relevant chunks = chunks of an expected document whose text matches `evidence`
  * unanswerable question -> `absent` is a regex that must match NO chunk (so abstaining is provably right)
`validate_labels` fails loudly if a label does not hold for the current index, so labels cannot silently rot.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.rag.models import Chunk


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answerable: bool
    topic: str = ""
    kind: str = ""                      # for unanswerable: not_in_kb | off_topic
    expected_docs: tuple[str, ...] = ()
    evidence: str = ""
    absent: str = ""

    def relevant_chunk_ids(self, chunks: list[Chunk]) -> set[str]:
        if not self.answerable:
            return set()
        rx = re.compile(self.evidence, re.I | re.S)
        return {c.chunk_id for c in chunks if c.doc_id in self.expected_docs and rx.search(c.text)}


def load_questions(path: Path) -> list[Question]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        try:
            out.append(Question(
                id=d["id"], question=d["question"], answerable=bool(d["answerable"]), topic=d.get("topic", ""),
                kind=d.get("kind", ""), expected_docs=tuple(d.get("expected_docs", ())),
                evidence=d.get("evidence", ""), absent=d.get("absent", "")))
        except KeyError as exc:
            raise ValueError(f"{path}:{n}: missing field {exc}") from exc
    ids = [q.id for q in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return out


@dataclass
class LabelReport:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def validate_labels(questions: list[Question], chunks: list[Chunk], known_docs: set[str] | None = None) -> LabelReport:
    rep, docs = LabelReport(), known_docs or {c.doc_id for c in chunks}
    for q in questions:
        if q.answerable:
            if not q.expected_docs or not q.evidence:
                rep.problems.append(f"{q.id}: answerable question needs expected_docs and evidence")
            elif unknown := set(q.expected_docs) - docs:
                rep.problems.append(f"{q.id}: unknown document(s) {sorted(unknown)}")
            elif not q.relevant_chunk_ids(chunks):
                rep.problems.append(f"{q.id}: evidence pattern matches no chunk of the expected documents")
        else:
            if not q.absent:
                rep.problems.append(f"{q.id}: unanswerable question needs an `absent` pattern")
            else:
                rx = re.compile(q.absent, re.I)
                if hit := next((c for c in chunks if rx.search(c.text)), None):
                    rep.problems.append(f"{q.id}: marked unanswerable but '{q.absent}' appears in {hit.doc_id} p{hit.page}")
    return rep
