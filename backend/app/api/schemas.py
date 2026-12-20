from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a smuggled `user_id` field is a 422, not ignored


class ChatRequest(_Strict):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = None


class CreateConversationRequest(_Strict):
    title: str | None = Field(None, max_length=120)


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime | str
    updated_at: datetime | str


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime | str
    metadata: dict[str, Any] = {}


class ProfileRequest(_Strict):
    display_name: str | None = Field(None, min_length=1, max_length=80)


class ProfileOut(BaseModel):
    id: str
    display_name: str | None
    email: str | None = None
    created_at: datetime | str
