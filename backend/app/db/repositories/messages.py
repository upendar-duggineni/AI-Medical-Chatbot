"""Message persistence."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.db.mongo import get_db


async def add(
    conversation_id: str,
    user_id: str,
    role: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> dict:
    db = get_db()
    doc = {
        "conversation_id": conversation_id,
        "user_id": user_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "created_at": datetime.now(timezone.utc),
    }
    result = await db.messages.insert_one(doc)
    doc["_id"] = result.inserted_id
    return doc


async def list_for_conversation(conversation_id: str, limit: int = 200) -> list[dict]:
    db = get_db()
    cursor = (
        db.messages.find({"conversation_id": conversation_id})
        .sort("created_at", 1)
        .limit(limit)
    )
    return [doc async for doc in cursor]


def to_public(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "conversation_id": doc["conversation_id"],
        "role": doc["role"],
        "content": doc["content"],
        "metadata": doc.get("metadata", {}),
        "created_at": doc["created_at"],
    }
