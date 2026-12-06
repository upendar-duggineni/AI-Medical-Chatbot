"""Conversation persistence."""
from __future__ import annotations

from datetime import datetime, timezone

from bson import ObjectId

from app.db.mongo import get_db


def _oid(value: str) -> ObjectId | None:
    try:
        return ObjectId(value)
    except Exception:
        return None


async def create(user_id: str, title: str) -> dict:
    db = get_db()
    now = datetime.now(timezone.utc)
    doc = {
        "user_id": user_id,
        "title": title[:120] or "New conversation",
        "created_at": now,
        "updated_at": now,
    }
    result = await db.conversations.insert_one(doc)
    doc["_id"] = result.inserted_id
    return doc


async def find(user_id: str, conversation_id: str) -> dict | None:
    db = get_db()
    oid = _oid(conversation_id)
    if oid is None:
        return None
    return await db.conversations.find_one({"_id": oid, "user_id": user_id})


async def list_for_user(user_id: str, limit: int = 50) -> list[dict]:
    db = get_db()
    cursor = (
        db.conversations.find({"user_id": user_id})
        .sort("updated_at", -1)
        .limit(limit)
    )
    return [doc async for doc in cursor]


async def touch(conversation_id: str, title: str | None = None) -> None:
    db = get_db()
    oid = _oid(conversation_id)
    if oid is None:
        return
    update: dict = {"updated_at": datetime.now(timezone.utc)}
    if title is not None:
        update["title"] = title[:120]
    await db.conversations.update_one({"_id": oid}, {"$set": update})


async def delete(user_id: str, conversation_id: str) -> bool:
    db = get_db()
    oid = _oid(conversation_id)
    if oid is None:
        return False
    result = await db.conversations.delete_one({"_id": oid, "user_id": user_id})
    if result.deleted_count:
        await db.messages.delete_many({"conversation_id": conversation_id})
        return True
    return False


def to_public(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "title": doc["title"],
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }
