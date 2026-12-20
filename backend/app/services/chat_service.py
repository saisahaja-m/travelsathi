"""One chat turn, end to end, as a stream of events (Phase 8 turns these into SSE).

route -> (greeting/off-topic/unsupported: fixed reply)
      -> railway: rewrite follow-up -> retrieve -> generate (stream) -> sources -> persist -> done

Persistence rules: the user's message is saved as soon as it is accepted; the assistant message is
saved only after a COMPLETE successful generation. A failed or interrupted turn leaves no partial
assistant message.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator

from app.agents import response_handlers as R
from app.agents.intent_router import IntentRouter, RouteDecision
from app.core.exceptions import AppError, ProviderUnavailableError
from app.memory.conversation_manager import ConversationManager
from app.providers.base import ProviderStreamInterrupted
from app.rag.generator import GeneratedAnswer, Generator
from app.rag.query_rewriter import QueryRewriter
from app.rag.retriever import Retriever

logger = logging.getLogger(__name__)
Event = dict[str, Any]


class ChatService:
    def __init__(self, manager: ConversationManager, router: IntentRouter, rewriter: QueryRewriter,
                 retriever: Retriever, generator: Generator) -> None:
        self.manager, self.router, self.rewriter = manager, router, rewriter
        self.retriever, self.generator = retriever, generator

    async def handle(self, user_id: str, message: str, conversation_id: str | None = None) -> AsyncIterator[Event]:
        # Ownership is verified by the repository on every call (404 for someone else's id).
        if conversation_id is None:
            conversation_id = (await self.manager.create(user_id)).id
        else:
            await self.manager.get(user_id, conversation_id)

        records = await self.manager.recent_history(user_id, conversation_id)
        history = self.manager.to_chat_messages(records)
        previous_intent = next((r.metadata.get("intent") for r in reversed(records) if r.role == "assistant"), None)

        decision = await self.router.route(message, history, previous_intent)
        if decision.intent == "invalid":  # empty / too long: nothing is stored
            yield {"type": "start", "conversation_id": conversation_id, "intent": "invalid"}
            yield {"type": "token", "text": decision.response}
            yield {"type": "done", "status": "rejected", "conversation_id": conversation_id}
            return

        await self.manager.add_user_message(user_id, conversation_id, message.strip())
        yield {"type": "start", "conversation_id": conversation_id, "intent": decision.intent}

        if not decision.use_rag:
            yield {"type": "token", "text": decision.response}
            meta = {"intent": decision.intent, "route_source": decision.source, "bypassed_rag": True}
            saved = await self.manager.add_assistant_message(user_id, conversation_id, decision.response, meta)
            yield {"type": "sources", "sources": []}
            yield {"type": "done", "status": "completed", "message_id": saved.id, "conversation_id": conversation_id}
            return

        try:
            rewrite = await self.rewriter.rewrite(message.strip(), history)
            retrieval = await asyncio.to_thread(self.retriever.retrieve, rewrite.query)
            final: GeneratedAnswer | None = None
            parts: list[str] = []
            async for ev in self.generator.stream(message.strip(), retrieval, history):
                if ev.kind == "token":
                    parts.append(ev.text)
                    yield {"type": "token", "text": ev.text}
                else:
                    final = ev.answer
        except ProviderUnavailableError as exc:
            yield {"type": "error", "code": "provider_unavailable", "message": exc.message}
            return
        except ProviderStreamInterrupted:
            logger.error("Stream interrupted mid-answer; nothing persisted")
            yield {"type": "error", "code": "stream_interrupted",
                   "message": "The answer was interrupted. Please ask again."}
            return

        assert final is not None
        text = "".join(parts)
        cites = [c.to_dict() for c in (final.citations or [])]
        meta = {
            "intent": "railway", "route_source": decision.source, "rewrite_method": rewrite.method,
            "rewritten_query": rewrite.query if rewrite.method != "none" else None,
            "abstained": final.abstained, "abstain_reason": final.abstain_reason,
            "retrieval_sufficient": retrieval.sufficient, "top_vector_score": round(retrieval.top_vector_score, 4),
            "sources": cites, "uncited": final.uncited, "invalid_markers": final.invalid_markers,
            "provider": final.provider, "model": final.model,
        }
        saved = await self.manager.add_assistant_message(user_id, conversation_id, text, meta)
        yield {"type": "sources", "sources": cites,
               "consulted": [c.to_dict() for c in final.consulted], "abstained": final.abstained}
        yield {"type": "done", "status": "abstained" if final.abstained else "completed",
               "message_id": saved.id, "conversation_id": conversation_id}
