"""JWT + bcrypt helpers."""
import jwt
import pytest

from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


class TestPasswordHashing:
    def test_hash_verifies(self):
        h = hash_password("hunter22!")
        assert verify_password("hunter22!", h)

    def test_wrong_password_rejected(self):
        h = hash_password("hunter22!")
        assert not verify_password("wrong", h)

    def test_different_salts_give_different_hashes(self):
        a = hash_password("same-password")
        b = hash_password("same-password")
        assert a != b
        assert verify_password("same-password", a)
        assert verify_password("same-password", b)


class TestJWT:
    def test_access_token_roundtrip(self):
        token = create_access_token("user-123")
        payload = decode_token(token, expected_type="access")
        assert payload["sub"] == "user-123"
        assert payload["type"] == "access"

    def test_refresh_token_roundtrip(self):
        token = create_refresh_token("user-456")
        payload = decode_token(token, expected_type="refresh")
        assert payload["sub"] == "user-456"
        assert payload["type"] == "refresh"

    def test_access_cannot_be_used_as_refresh(self):
        token = create_access_token("user-123")
        with pytest.raises(jwt.InvalidTokenError):
            decode_token(token, expected_type="refresh")

    def test_garbage_token_rejected(self):
        with pytest.raises(jwt.InvalidTokenError):
            decode_token("not-a-real-token", expected_type="access")
