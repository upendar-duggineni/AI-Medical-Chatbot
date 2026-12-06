"""/api/auth endpoints through the FastAPI app with a mock Mongo."""
import pytest

SIGNUP = {"email": "alice@example.com", "password": "hunter22!", "name": "Alice"}


class TestSignup:
    async def test_creates_account_and_returns_tokens(self, client):
        res = await client.post("/api/auth/signup", json=SIGNUP)
        assert res.status_code == 201
        body = res.json()
        assert body["access_token"]
        assert body["refresh_token"]
        assert body["token_type"] == "bearer"

    async def test_duplicate_email_rejected(self, client):
        await client.post("/api/auth/signup", json=SIGNUP)
        res = await client.post("/api/auth/signup", json=SIGNUP)
        assert res.status_code == 409

    async def test_weak_password_rejected(self, client):
        res = await client.post(
            "/api/auth/signup",
            json={**SIGNUP, "password": "short"},
        )
        assert res.status_code == 422


class TestLogin:
    async def test_login_succeeds_with_valid_creds(self, client):
        await client.post("/api/auth/signup", json=SIGNUP)
        res = await client.post(
            "/api/auth/login",
            json={"email": SIGNUP["email"], "password": SIGNUP["password"]},
        )
        assert res.status_code == 200
        assert res.json()["access_token"]

    async def test_login_fails_with_wrong_password(self, client):
        await client.post("/api/auth/signup", json=SIGNUP)
        res = await client.post(
            "/api/auth/login",
            json={"email": SIGNUP["email"], "password": "nope-nope-nope"},
        )
        assert res.status_code == 401

    async def test_login_fails_for_unknown_user(self, client):
        res = await client.post(
            "/api/auth/login",
            json={"email": "ghost@example.com", "password": "doesnotmatter"},
        )
        assert res.status_code == 401


class TestMe:
    async def test_me_requires_token(self, client):
        res = await client.get("/api/auth/me")
        assert res.status_code == 401

    async def test_me_returns_profile_with_valid_token(self, client):
        signup = await client.post("/api/auth/signup", json=SIGNUP)
        token = signup.json()["access_token"]
        res = await client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["email"] == SIGNUP["email"]
        assert body["name"] == SIGNUP["name"]

    async def test_me_rejects_garbage_token(self, client):
        res = await client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer nonsense"},
        )
        assert res.status_code == 401


class TestRefresh:
    async def test_refresh_returns_new_tokens(self, client):
        signup = await client.post("/api/auth/signup", json=SIGNUP)
        refresh_token = signup.json()["refresh_token"]
        res = await client.post(
            "/api/auth/refresh",
            json={"refresh_token": refresh_token},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["access_token"]
        assert body["refresh_token"]

    async def test_access_token_cannot_be_used_as_refresh(self, client):
        signup = await client.post("/api/auth/signup", json=SIGNUP)
        access_token = signup.json()["access_token"]
        res = await client.post(
            "/api/auth/refresh",
            json={"refresh_token": access_token},
        )
        assert res.status_code == 401
