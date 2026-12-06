"""/api/conversations CRUD, seeded through the repositories directly."""
import pytest_asyncio


@pytest_asyncio.fixture
async def auth_header(client):
    signup = await client.post(
        "/api/auth/signup",
        json={"email": "bob@example.com", "password": "hunter22!", "name": "Bob"},
    )
    token = signup.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


async def _seed_conversation(user_email: str, title: str = "Headache follow-up") -> str:
    """Create a conversation + one message directly via the repos."""
    from app.db.repositories import conversations as conv_repo
    from app.db.repositories import messages as msg_repo
    from app.db.repositories import users as users_repo

    user = await users_repo.find_by_email(user_email)
    conv = await conv_repo.create(str(user["_id"]), title=title)
    await msg_repo.add(
        conversation_id=str(conv["_id"]),
        user_id=str(user["_id"]),
        role="user",
        content="My head hurts",
    )
    return str(conv["_id"])


async def test_list_conversations_empty(client, auth_header):
    res = await client.get("/api/conversations", headers=auth_header)
    assert res.status_code == 200
    assert res.json() == []


async def test_list_conversations_requires_auth(client):
    res = await client.get("/api/conversations")
    assert res.status_code == 401


async def test_list_returns_seeded_conversation(client, auth_header):
    await _seed_conversation("bob@example.com")
    res = await client.get("/api/conversations", headers=auth_header)
    assert res.status_code == 200
    rows = res.json()
    assert len(rows) == 1
    assert rows[0]["title"] == "Headache follow-up"


async def test_get_conversation_returns_messages(client, auth_header):
    cid = await _seed_conversation("bob@example.com")
    res = await client.get(f"/api/conversations/{cid}", headers=auth_header)
    assert res.status_code == 200
    body = res.json()
    assert body["conversation"]["id"] == cid
    assert len(body["messages"]) == 1
    assert body["messages"][0]["content"] == "My head hurts"


async def test_cannot_access_another_users_conversation(client, auth_header):
    cid = await _seed_conversation("bob@example.com")

    # Second account tries to read Bob's conversation
    other = await client.post(
        "/api/auth/signup",
        json={"email": "carol@example.com", "password": "hunter22!", "name": "Carol"},
    )
    other_token = other.json()["access_token"]
    res = await client.get(
        f"/api/conversations/{cid}",
        headers={"Authorization": f"Bearer {other_token}"},
    )
    assert res.status_code == 404


async def test_delete_conversation(client, auth_header):
    cid = await _seed_conversation("bob@example.com")
    res = await client.delete(f"/api/conversations/{cid}", headers=auth_header)
    assert res.status_code == 204
    # Gone
    res = await client.get(f"/api/conversations/{cid}", headers=auth_header)
    assert res.status_code == 404
