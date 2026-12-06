"""Pydantic schemas for conversations and messages."""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: str
    conversation_id: str
    role: str  # "user" | "assistant"
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationWithMessages(BaseModel):
    conversation: ConversationOut
    messages: list[MessageOut]
