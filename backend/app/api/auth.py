"""Signup, login, refresh, and current-user endpoints."""
from __future__ import annotations

import jwt
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_current_user
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    verify_password,
)
from app.db.repositories import users as users_repo
from app.db.repositories.users import UserExists
from app.models.auth import (
    LoginRequest,
    RefreshRequest,
    SignUpRequest,
    TokenPair,
    UserOut,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _tokens_for(user_id: str) -> TokenPair:
    return TokenPair(
        access_token=create_access_token(user_id),
        refresh_token=create_refresh_token(user_id),
    )


@router.post("/signup", response_model=TokenPair, status_code=status.HTTP_201_CREATED)
async def signup(payload: SignUpRequest):
    try:
        user = await users_repo.create_user(
            email=payload.email,
            password=payload.password,
            name=payload.name,
        )
    except UserExists as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return _tokens_for(str(user["_id"]))


@router.post("/login", response_model=TokenPair)
async def login(payload: LoginRequest):
    user = await users_repo.find_by_email(payload.email)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return _tokens_for(str(user["_id"]))


@router.post("/refresh", response_model=TokenPair)
async def refresh(payload: RefreshRequest):
    try:
        data = decode_token(payload.refresh_token, expected_type="refresh")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Refresh token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid refresh token")

    user_id = data.get("sub")
    if not user_id or not await users_repo.find_by_id(user_id):
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    return _tokens_for(user_id)


@router.get("/me", response_model=UserOut)
async def me(user: dict = Depends(get_current_user)):
    return users_repo.to_public(user)
