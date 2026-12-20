"""Conversation lifecycle + history loading. Knows nothing about retrieval or the LLM:
conversation memory and the knowledge base are deliberately separate."""
from __future__ import annotations

import re

from app.database.repositories import ConversationRecord, ConversationRepository, MessageRecord
from app.providers.base import ChatMessage

DEFAULT_TITLE = "New conversation"
TITLE_MAX = 60


def title_from_message(message: str) -> str:
    t = re.sub(r"\s+", " ", message).strip()
    if not t:
        return DEFAULT_TITLE
    return t if len(t) <= TITLE_MAX else t[: TITLE_MAX - 1].rstrip() + "…"


class ConversationManager:
    def __init__(self, repo: ConversationRepository, max_history_messages: int = 10) -> None:
        self.repo = repo
        self.max_history_messages = max_history_messages

    async def create(self, user_id: str, title: str | None = None) -> ConversationRecord:
        return await self.repo.create_conversation(user_id, title or DEFAULT_TITLE)

    async def get(self, user_id: str, conversation_id: str) -> ConversationRecord:
        return await self.repo.get_conversation(user_id, conversation_id)

    async def list(self, user_id: str) -> list[ConversationRecord]:
        return await self.repo.list_conversations(user_id)

    async def delete(self, user_id: str, conversation_id: str) -> None:
        await self.repo.delete_conversation(user_id, conversation_id)

    async def messages(self, user_id: str, conversation_id: str) -> list[MessageRecord]:
        return await self.repo.list_messages(user_id, conversation_id)

    async def recent_history(self, user_id: str, conversation_id: str) -> list[MessageRecord]:
        """The last N persisted messages (never the whole conversation)."""
        return await self.repo.list_messages(user_id, conversation_id, limit=self.max_history_messages)

    @staticmethod
    def to_chat_messages(records: list[MessageRecord]) -> list[ChatMessage]:
        return [ChatMessage(r.role, r.content) for r in records if r.role in ("user", "assistant")]  # type: ignore[arg-type]

    async def add_user_message(self, user_id: str, conversation_id: str, content: str) -> MessageRecord:
        conv = await self.repo.get_conversation(user_id, conversation_id)
        msg = await self.repo.add_message(user_id, conversation_id, "user", content)
        if conv.title == DEFAULT_TITLE:
            await self.repo.set_title(user_id, conversation_id, title_from_message(content))
        return msg

    async def add_assistant_message(self, user_id: str, conversation_id: str, content: str,
                                    metadata: dict | None = None) -> MessageRecord:
        return await self.repo.add_message(user_id, conversation_id, "assistant", content, metadata)
