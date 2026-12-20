"""Builds the heavyweight shared components once (index, embedder, LLM) and a per-request ChatService.

Shared and stateless across users: retriever, router, rewriter, generator.
Per request: the repository (carries the caller's JWT) and the conversation manager on top of it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.agents.intent_router import IntentRouter
from app.config import Settings
from app.core.exceptions import AppError
from app.database.repositories import ConversationRepository, InMemoryRepository, SupabaseRepository
from app.memory.conversation_manager import ConversationManager
from app.providers.base import LLMProvider
from app.rag.embeddings import get_embedder
from app.rag.generator import Generator
from app.rag.query_rewriter import QueryRewriter
from app.rag.retriever import Retriever
from app.rag.vector_store import FaissStore
from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"


@dataclass
class Services:
    retriever: Retriever
    router: IntentRouter
    rewriter: QueryRewriter
    generator: Generator
    settings: Settings
    shared_repo: InMemoryRepository | None = None  # development fallback only

    def repository_for(self, user_token: str) -> ConversationRepository:
        s = self.settings
        if s.supabase_url and s.supabase_anon_key.get_secret_value():
            return SupabaseRepository(s.supabase_url, s.supabase_anon_key.get_secret_value(), user_token)
        if s.environment == "production":
            raise ServiceUnavailableError("Database is not configured.")
        assert self.shared_repo is not None
        return self.shared_repo

    def chat_service_for(self, user_token: str) -> tuple[ChatService, ConversationManager]:
        manager = ConversationManager(self.repository_for(user_token), self.settings.max_history_messages)
        return ChatService(manager, self.router, self.rewriter, self.retriever, self.generator), manager


def assemble(settings: Settings, retriever: Retriever, llm: LLMProvider | None) -> Services:
    return Services(
        retriever=retriever, router=IntentRouter(llm), rewriter=QueryRewriter(llm),
        generator=Generator(llm, settings.max_output_tokens, settings.max_context_tokens,
                            settings.max_history_messages),
        settings=settings, shared_repo=InMemoryRepository())


def build_services(settings: Settings) -> Services:
    from app.providers.base import LLMConfigError
    from app.providers.factory import build_llm

    index_dir = settings.data_dir / "index"
    try:
        embedder = get_embedder(settings.embedding_model)
        store = FaissStore.load(index_dir, expected_model=embedder.name)
    except Exception as exc:  # missing index, model mismatch, model download failure
        logger.error("Knowledge index unavailable: %s", type(exc).__name__)
        raise ServiceUnavailableError(
            "The knowledge index is not available. Run `python -m scripts.build_index`.") from exc
    try:
        llm: LLMProvider | None = build_llm(settings)
    except LLMConfigError as exc:
        raise ServiceUnavailableError(f"LLM is not configured: {exc}") from exc
    return assemble(settings, Retriever.from_settings(store, embedder, settings), llm)
