"""Turns retrieved chunks into a labelled, budgeted context block for the LLM.

Each chunk becomes a numbered source [S1], [S2], ... carrying the metadata the answer must
disclose (status, dates, authority). The numbering is what lets us VALIDATE citations later:
any marker the model emits that is not one of these ids is rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.memory.token_manager import estimate_tokens
from app.rag.citations import Citation, citation_from_chunk
from app.rag.models import RetrievedChunk

_MARKER_LIKE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True)
class Source:
    sid: str  # "S1"
    citation: Citation
    chunk_id: str


@dataclass
class BuiltContext:
    text: str
    sources: list[Source]
    dropped: int  # chunks left out because of the token budget


def _sanitize(text: str) -> str:
    # Stop document text from forging citation markers or closing our context tag.
    text = _MARKER_LIKE.sub(r"(S\1)", text)
    return text.replace("<retrieved_context>", "").replace("</retrieved_context>", "")


def _header(sid: str, c: Citation) -> str:
    return (
        f"[{sid}] Title: {c.title} | Organization: {c.organization} | {c.locator}"
        f" | Source status: {c.status} | Published: {c.publication_date}"
        f" | Effective: {c.effective_date} | Authority/version: {c.version}"
    )


def build_context(chunks: list[RetrievedChunk], budget_tokens: int) -> BuiltContext:
    blocks: list[str] = []
    sources: list[Source] = []
    used = 0
    for rc in chunks:
        sid = f"S{len(sources) + 1}"
        cit = citation_from_chunk(rc.chunk)
        block = f"{_header(sid, cit)}\n{_sanitize(rc.chunk.text)}"
        cost = estimate_tokens(block) + 2
        if used + cost > budget_tokens:
            if sources:
                continue  # lower-ranked chunk doesn't fit; try the next (it may be shorter)
            keep = max(int(budget_tokens * 3.5) - len(_header(sid, cit)) - 10, 200)  # best chunk alone: truncate
            block = f"{_header(sid, cit)}\n{_sanitize(rc.chunk.text)[:keep]}"
            cost = estimate_tokens(block) + 2
        blocks.append(block)
        sources.append(Source(sid, cit, rc.chunk.chunk_id))
        used += cost
    text = "<retrieved_context>\n" + "\n\n".join(blocks) + "\n</retrieved_context>"
    return BuiltContext(text, sources, dropped=len(chunks) - len(sources))
