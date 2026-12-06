"""List, read and delete the current user's conversations."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_current_user
from app.db.repositories import conversations as conv_repo
from app.db.repositories import messages as msg_repo
from app.models.chat import ConversationOut, ConversationWithMessages

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get("", response_model=list[ConversationOut])
async def list_conversations(user: dict = Depends(get_current_user)):
    docs = await conv_repo.list_for_user(str(user["_id"]))
    return [conv_repo.to_public(d) for d in docs]


@router.get("/{conversation_id}", response_model=ConversationWithMessages)
async def get_conversation(conversation_id: str, user: dict = Depends(get_current_user)):
    conv = await conv_repo.find(str(user["_id"]), conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    msgs = await msg_repo.list_for_conversation(conversation_id)
    return {
        "conversation": conv_repo.to_public(conv),
        "messages": [msg_repo.to_public(m) for m in msgs],
    }


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, user: dict = Depends(get_current_user)):
    ok = await conv_repo.delete(str(user["_id"]), conversation_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return None
