"""Shared pytest fixtures: env defaults + mock Mongo + async HTTP client."""
from __future__ import annotations

import os

# Set deterministic test env BEFORE any app module is imported.
os.environ.setdefault("JWT_SECRET", "x" * 64)
os.environ.setdefault("JWT_ACCESS_TTL_MIN", "30")
os.environ.setdefault("JWT_REFRESH_TTL_DAYS", "14")
os.environ.setdefault("ENABLE_RAG", "false")  # avoid pulling in RAG for most tests

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from mongomock_motor import AsyncMongoMockClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db import mongo as mongo_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest_asyncio.fixture
async def mock_db():
    """Swap the real Motor client for an in-memory mongomock Motor client."""
    client = AsyncMongoMockClient()
    db = client["medchat_test"]
    try:
        await db.users.create_index("email", unique=True)
    except Exception:
        pass
    mongo_mod._client = client
    mongo_mod._db = db
    try:
        yield db
    finally:
        mongo_mod._client = None
        mongo_mod._db = None


@pytest_asyncio.fixture
async def client(mock_db):
    """Return an httpx.AsyncClient pointed at the FastAPI app (lifespan bypassed)."""
    # Import here so env tweaks above are picked up by settings.
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c
