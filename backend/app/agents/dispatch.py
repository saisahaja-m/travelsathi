"""Glue between the router and the RAG pipeline (the pipeline itself arrives in Phases 5-8).

`rag_handler` is only ever awaited when the router says intent == "railway". Everything else is
answered from fixed strings, so greetings and off-topic messages cannot trigger embeddings,
vector search or generation.
"""
from __future__ import annotations

from typing import Awaitable, Callable

from app.agents.intent_router import IntentRouter, RouteDecision
from app.providers.base import ChatMessage

RagHandler = Callable[[str, RouteDecision], Awaitable[object]]


async def dispatch(
    message: str,
    router: IntentRouter,
    rag_handler: RagHandler,
    history: list[ChatMessage] | None = None,
    previous_intent: str | None = None,
) -> tuple[RouteDecision, object]:
    decision = await router.route(message, history, previous_intent)
    if decision.use_rag:
        return decision, await rag_handler(message.strip(), decision)
    assert decision.response is not None  # every non-RAG decision carries a fixed reply
    return decision, decision.response
