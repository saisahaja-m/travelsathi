"""Conversation and chat endpoints. Every route requires a verified user; user_id never comes from the client."""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    ChatRequest, ConversationOut, CreateConversationRequest, MessageOut, ProfileOut, ProfileRequest,
)
from app.api.sse import PING, SSE_HEADERS, format_sse
from app.auth import AuthUser, get_current_user
from app.services.container import Services, build_services

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["api"])
HEARTBEAT_S = 15.0
_build_lock = threading.Lock()


async def get_services(request: Request) -> Services:
    app = request.app
    if app.state.services is None:
        def _build() -> None:
            with _build_lock:
                if app.state.services is None:
                    app.state.services = build_services(app.state.settings)
        await asyncio.to_thread(_build)  # loading the index/model must not block the event loop
    return app.state.services


def _conv(c) -> ConversationOut:
    return ConversationOut(id=c.id, title=c.title, created_at=c.created_at, updated_at=c.updated_at)


def _msg(m) -> MessageOut:
    return MessageOut(id=m.id, role=m.role, content=m.content, created_at=m.created_at, metadata=m.metadata)


@router.post("/auth/profile", response_model=ProfileOut)
async def upsert_profile(body: ProfileRequest, user: AuthUser = Depends(get_current_user),
                         svc: Services = Depends(get_services)):
    """Create the caller's profile row on first login (idempotent). The id is the verified token subject."""
    rec = await svc.repository_for(user.token).upsert_profile(user.user_id, body.display_name)
    return ProfileOut(id=rec.id, display_name=rec.display_name, email=user.email, created_at=rec.created_at)


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(user: AuthUser = Depends(get_current_user), svc: Services = Depends(get_services)):
    _, manager = svc.chat_service_for(user.token)
    return [_conv(c) for c in await manager.list(user.user_id)]


@router.post("/conversations", response_model=ConversationOut, status_code=201)
async def create_conversation(body: CreateConversationRequest, user: AuthUser = Depends(get_current_user),
                              svc: Services = Depends(get_services)):
    _, manager = svc.chat_service_for(user.token)
    return _conv(await manager.create(user.user_id, body.title))


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def get_conversation(conversation_id: str, user: AuthUser = Depends(get_current_user),
                           svc: Services = Depends(get_services)):
    _, manager = svc.chat_service_for(user.token)
    return _conv(await manager.get(user.user_id, conversation_id))


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, user: AuthUser = Depends(get_current_user),
                              svc: Services = Depends(get_services)):
    _, manager = svc.chat_service_for(user.token)
    await manager.delete(user.user_id, conversation_id)
    return Response(status_code=204)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
async def list_messages(conversation_id: str, user: AuthUser = Depends(get_current_user),
                        svc: Services = Depends(get_services)):
    _, manager = svc.chat_service_for(user.token)
    return [_msg(m) for m in await manager.messages(user.user_id, conversation_id)]


async def _sse_body(first: dict, events: AsyncIterator[dict]) -> AsyncIterator[str]:
    """Emit the already-pulled first event, then the rest, with keep-alive pings during long waits.
    Unexpected failures become a generic `error` event (no internals leaked)."""
    pending: asyncio.Future | None = None
    try:
        yield format_sse(first)
        while True:
            pending = asyncio.ensure_future(events.__anext__())
            while True:
                done, _ = await asyncio.wait({pending}, timeout=HEARTBEAT_S)
                if done:
                    break
                yield PING  # not cancelling the pending read: it keeps running
            try:
                ev = pending.result()
            except StopAsyncIteration:
                return
            yield format_sse(ev)
            if ev["type"] == "error":
                return
    except asyncio.CancelledError:  # client went away: nothing partial was persisted by the service
        logger.info("Client disconnected mid-stream")
        raise
    except Exception:
        logger.exception("Unexpected error while streaming")
        yield format_sse({"type": "error", "code": "internal_error", "message": "Something went wrong. Please try again."})
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
        await events.aclose()  # type: ignore[attr-defined]


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, user: AuthUser = Depends(get_current_user),
                      svc: Services = Depends(get_services)):
    chat, _ = svc.chat_service_for(user.token)
    events = chat.handle(user.user_id, body.message, body.conversation_id)
    # Pull the first event BEFORE returning the response so problems that occur up front (unknown or
    # foreign conversation_id -> 404, database down -> 503) are proper HTTP errors, not 200 + error event.
    try:
        first = await events.__anext__()
    except StopAsyncIteration:  # pragma: no cover - the service always emits at least `start`
        first = {"type": "error", "code": "internal_error", "message": "Empty response."}
    except BaseException:
        await events.aclose()
        raise
    return StreamingResponse(_sse_body(first, events), media_type="text/event-stream", headers=SSE_HEADERS)
