"""Conversation/message persistence behind one interface.

Every method takes the authenticated `user_id` and scopes by it. A conversation that belongs to
someone else is indistinguishable from one that does not exist (NotFoundError / HTTP 404), so
IDs cannot be probed. Implementations:

  InMemoryRepository   dev/tests; same semantics as the real one.
  SupabaseRepository   PostgREST over HTTP using the USER'S JWT, so Postgres Row Level Security
                       (Phase 9 migrations) is enforced as well as the explicit user_id filters.
"""
from __future__ import annotations

import itertools
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx

from app.core.exceptions import AuthenticationError, DatabaseError, NotFoundError

logger = logging.getLogger(__name__)
ROLES = {"user", "assistant"}
MAX_MESSAGES_FETCH = 500


@dataclass
class ConversationRecord:
    id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str


@dataclass
class MessageRecord:
    id: str
    conversation_id: str
    user_id: str
    role: str
    content: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ConversationRepository(Protocol):
    async def create_conversation(self, user_id: str, title: str) -> ConversationRecord: ...
    async def get_conversation(self, user_id: str, conversation_id: str) -> ConversationRecord: ...
    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]: ...
    async def delete_conversation(self, user_id: str, conversation_id: str) -> None: ...
    async def add_message(self, user_id: str, conversation_id: str, role: str, content: str,
                          metadata: dict[str, Any] | None = None) -> MessageRecord: ...
    async def list_messages(self, user_id: str, conversation_id: str, limit: int | None = None) -> list[MessageRecord]: ...
    async def set_title(self, user_id: str, conversation_id: str, title: str) -> None: ...


def valid_uuid(value: str) -> str:
    """Reject anything that is not a UUID before it is used in a query (no filter injection)."""
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, AttributeError, TypeError):
        raise NotFoundError("Conversation not found.") from None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ====================================================================== in-memory
class InMemoryRepository:
    def __init__(self) -> None:
        self._conv: dict[str, ConversationRecord] = {}
        self._msgs: dict[str, list[MessageRecord]] = {}
        self._tick = itertools.count()

    def _stamp(self) -> str:
        return f"{_now()}#{next(self._tick):06d}"  # strictly increasing, keeps ordering deterministic

    def _owned(self, user_id: str, conversation_id: str) -> ConversationRecord:
        c = self._conv.get(valid_uuid(conversation_id))
        if c is None or c.user_id != user_id:
            raise NotFoundError("Conversation not found.")
        return c

    async def create_conversation(self, user_id: str, title: str) -> ConversationRecord:
        now = self._stamp()
        c = ConversationRecord(str(uuid.uuid4()), user_id, title, now, now)
        self._conv[c.id], self._msgs[c.id] = c, []
        return c

    async def get_conversation(self, user_id: str, conversation_id: str) -> ConversationRecord:
        return self._owned(user_id, conversation_id)

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        mine = [c for c in self._conv.values() if c.user_id == user_id]
        return sorted(mine, key=lambda c: c.updated_at, reverse=True)[:limit]

    async def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        c = self._owned(user_id, conversation_id)
        del self._conv[c.id], self._msgs[c.id]

    async def add_message(self, user_id, conversation_id, role, content, metadata=None) -> MessageRecord:
        if role not in ROLES:
            raise ValueError(f"invalid role {role!r}")
        c = self._owned(user_id, conversation_id)
        m = MessageRecord(str(uuid.uuid4()), c.id, user_id, role, content, self._stamp(), dict(metadata or {}))
        self._msgs[c.id].append(m)
        c.updated_at = m.created_at
        return m

    async def list_messages(self, user_id, conversation_id, limit=None) -> list[MessageRecord]:
        c = self._owned(user_id, conversation_id)
        msgs = list(self._msgs[c.id])
        return msgs[-limit:] if limit else msgs

    async def set_title(self, user_id, conversation_id, title) -> None:
        self._owned(user_id, conversation_id).title = title


# ====================================================================== Supabase / PostgREST

    async def upsert_profile(self, user_id: str, display_name: str | None) -> "ProfileRecord":
        profiles = self.__dict__.setdefault("_profiles", {})
        old = profiles.get(user_id)
        rec = ProfileRecord(user_id, display_name if display_name is not None else (old.display_name if old else None),
                            old.created_at if old else datetime.now(timezone.utc).isoformat())
        profiles[user_id] = rec
        return rec


class SupabaseRepository:
    def __init__(self, base_url: str, anon_key: str, user_jwt: str,
                 client: httpx.AsyncClient | None = None, timeout_s: float = 10.0) -> None:
        self._base = base_url.rstrip("/") + "/rest/v1"
        self._headers = {"apikey": anon_key, "Authorization": f"Bearer {user_jwt}",
                         "Content-Type": "application/json"}
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def _request(self, method: str, table: str, *, params: dict[str, str] | None = None,
                       json: Any = None, prefer: str = "return=representation") -> list[dict]:
        try:
            resp = await self._client.request(method, f"{self._base}/{table}", params=params, json=json,
                                              headers={**self._headers, "Prefer": prefer})
        except httpx.HTTPError as exc:
            logger.error("Supabase request failed: %s", type(exc).__name__)
            raise DatabaseError("The database is temporarily unavailable.") from exc
        if resp.status_code in (401, 403):
            raise AuthenticationError("Your session is invalid or has expired. Please log in again.")
        if resp.status_code >= 400:
            logger.error("Supabase %s %s -> %s %s", method, table, resp.status_code, resp.text[:200])
            raise DatabaseError("The database request failed.")
        return resp.json() if resp.content else []

    @staticmethod
    def _conv(r: dict) -> ConversationRecord:
        return ConversationRecord(r["id"], r["user_id"], r["title"], r["created_at"], r["updated_at"])

    @staticmethod
    def _msg(r: dict) -> MessageRecord:
        return MessageRecord(r["id"], r["conversation_id"], r["user_id"], r["role"], r["content"],
                             r["created_at"], r.get("metadata") or {})

    async def create_conversation(self, user_id: str, title: str) -> ConversationRecord:
        rows = await self._request("POST", "conversations", json={"user_id": valid_uuid(user_id), "title": title})
        return self._conv(rows[0])

    async def get_conversation(self, user_id: str, conversation_id: str) -> ConversationRecord:
        rows = await self._request("GET", "conversations", params={
            "select": "*", "id": f"eq.{valid_uuid(conversation_id)}", "user_id": f"eq.{valid_uuid(user_id)}"})
        if not rows:
            raise NotFoundError("Conversation not found.")
        return self._conv(rows[0])

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        rows = await self._request("GET", "conversations", params={
            "select": "*", "user_id": f"eq.{valid_uuid(user_id)}", "order": "updated_at.desc", "limit": str(limit)})
        return [self._conv(r) for r in rows]

    async def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        rows = await self._request("DELETE", "conversations", params={
            "id": f"eq.{valid_uuid(conversation_id)}", "user_id": f"eq.{valid_uuid(user_id)}"})
        if not rows:
            raise NotFoundError("Conversation not found.")

    async def add_message(self, user_id, conversation_id, role, content, metadata=None) -> MessageRecord:
        if role not in ROLES:
            raise ValueError(f"invalid role {role!r}")
        await self.get_conversation(user_id, conversation_id)  # ownership check (404 if not yours)
        # conversations.updated_at is bumped by a database trigger (see Phase 9 migration), so
        # ordering never depends on the application server's clock.
        rows = await self._request("POST", "messages", json={
            "conversation_id": valid_uuid(conversation_id), "user_id": valid_uuid(user_id),
            "role": role, "content": content, "metadata": metadata or {}})
        return self._msg(rows[0])

    async def list_messages(self, user_id, conversation_id, limit=None) -> list[MessageRecord]:
        params = {"select": "*", "conversation_id": f"eq.{valid_uuid(conversation_id)}",
                  "user_id": f"eq.{valid_uuid(user_id)}"}
        if limit:  # newest N, returned oldest-first
            rows = await self._request("GET", "messages", params={**params, "order": "created_at.desc", "limit": str(limit)})
            rows.reverse()
        else:
            rows = await self._request("GET", "messages", params={
                **params, "order": "created_at.asc", "limit": str(MAX_MESSAGES_FETCH)})
        if not rows:  # empty conversation, or not yours / not found: only the latter must raise
            await self.get_conversation(user_id, conversation_id)
        return [self._msg(r) for r in rows]

    async def set_title(self, user_id, conversation_id, title) -> None:
        rows = await self._request("PATCH", "conversations", json={"title": title}, params={
            "id": f"eq.{valid_uuid(conversation_id)}", "user_id": f"eq.{valid_uuid(user_id)}"})
        if not rows:
            raise NotFoundError("Conversation not found.")

    async def upsert_profile(self, user_id: str, display_name: str | None) -> "ProfileRecord":
        body: dict[str, Any] = {"id": valid_uuid(user_id)}
        if display_name is not None:  # omitted => existing name is kept on conflict
            body["display_name"] = display_name
        rows = await self._request("POST", "profiles", params={"on_conflict": "id"}, json=body,
                                   prefer="resolution=merge-duplicates,return=representation")
        r = rows[0]
        return ProfileRecord(r["id"], r.get("display_name"), r["created_at"])


# ------------------------------------------------------------------ profiles
@dataclass
class ProfileRecord:
    id: str
    display_name: str | None
    created_at: str
