"""User persistence."""
from __future__ import annotations

from datetime import datetime, timezone

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from app.core.security import hash_password
from app.db.mongo import get_db


class UserExists(Exception):
    pass


async def create_user(email: str, password: str, name: str) -> dict:
    db = get_db()
    now = datetime.now(timezone.utc)
    doc = {
        "email": email.lower().strip(),
        "name": name.strip(),
        "password_hash": hash_password(password),
        "created_at": now,
    }
    try:
        result = await db.users.insert_one(doc)
    except DuplicateKeyError as exc:
        raise UserExists("An account with this email already exists.") from exc
    doc["_id"] = result.inserted_id
    return doc


async def find_by_email(email: str) -> dict | None:
    db = get_db()
    return await db.users.find_one({"email": email.lower().strip()})


async def find_by_id(user_id: str) -> dict | None:
    db = get_db()
    try:
        oid = ObjectId(user_id)
    except Exception:
        return None
    return await db.users.find_one({"_id": oid})


def to_public(user: dict) -> dict:
    return {
        "id": str(user["_id"]),
        "email": user["email"],
        "name": user["name"],
        "created_at": user["created_at"],
    }
