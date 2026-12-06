"""Async MongoDB client managed via FastAPI's lifespan."""
from __future__ import annotations

import logging

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING

from app.core.config import get_settings

logger = logging.getLogger("app.db")

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect() -> None:
    """Open the Mongo connection and ensure required indexes."""
    global _client, _db
    settings = get_settings()
    _client = AsyncIOMotorClient(settings.mongo_url)
    _db = _client[settings.mongo_db]

    await _db.users.create_index("email", unique=True)
    await _db.conversations.create_index([("user_id", ASCENDING), ("updated_at", DESCENDING)])
    await _db.messages.create_index([("conversation_id", ASCENDING), ("created_at", ASCENDING)])

    logger.info("Mongo connected: %s / %s", settings.mongo_url, settings.mongo_db)


async def disconnect() -> None:
    global _client, _db
    if _client is not None:
        _client.close()
    _client = None
    _db = None


def get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Mongo is not connected; call connect() on startup.")
    return _db
