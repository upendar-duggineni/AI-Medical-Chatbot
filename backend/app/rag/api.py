"""RAG-backed chat endpoints. Persists every turn to MongoDB under the authenticated user."""
from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.repositories import conversations as conv_repo
from app.db.repositories import messages as msg_repo
from app.india import banned as india_banned
from app.india.data_loader import emergency_numbers as india_emergency
from app.rag.drugs import openfda as openfda_mod
from app.rag.drugs import router as drug_router_mod

from .agent import run_turn
from .pipeline import ask
from .search import index_info

logger = logging.getLogger("rag.api")
router = APIRouter(prefix="/api", tags=["chat"])


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=100)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class Source(BaseModel):
    n: int
    title: str
    url: str


class AskResponse(BaseModel):
    mode: str
    answer: str
    sources: list[Source] = Field(default_factory=list)
    attribution: str
    disclaimer: str
    red_flags: list[str] = Field(default_factory=list)
    debug: list[dict] | None = None


def _title_from_message(msg: str) -> str:
    """Build a conversation title from the first user message."""
    first_line = msg.strip().splitlines()[0] if msg.strip() else "New conversation"
    return first_line[:80]


@router.post("/agent/chat")
async def agent_chat(
    request: AgentChatRequest,
    current_user: dict = Depends(get_current_user),
):
    message = request.message.strip()
    user_id = str(current_user["_id"])

    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Find or create the conversation.
    conversation = None
    if request.conversation_id:
        conversation = await conv_repo.find(user_id, request.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

    if conversation is None:
        conversation = await conv_repo.create(user_id, title=_title_from_message(message))

    conversation_id = str(conversation["_id"])

    # Persist the user message BEFORE running the agent, so partial failures
    # do not lose the user's input.
    await msg_repo.add(
        conversation_id=conversation_id,
        user_id=user_id,
        role="user",
        content=message,
    )

    try:
        result = run_turn(session_id=conversation_id, message=message)
    except FileNotFoundError:
        logger.exception("RAG knowledge base is unavailable")
        raise HTTPException(status_code=503, detail="The knowledge base is not set up yet.")
    except ValueError:
        logger.exception("RAG knowledge base file is invalid")
        raise HTTPException(status_code=503, detail="The knowledge base file is invalid.")
    except Exception:
        logger.exception("Agent chat request failed")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

    # Drug-aware side channels: route the query, attach FDA recall signals when
    # the user clearly asked about a medication, and flag CDSCO-banned drugs.
    drug_route = None
    recalls_side: list[dict] = []
    india_banned_warnings: list[dict] = []
    india_emergency_side: dict | None = None
    if get_settings().enable_drug_rag and result.get("mode") not in {"emergency", "dose_refused"}:
        try:
            route = drug_router_mod.route_query(message)
            drug_route = route.to_dict()
            india_context = drug_router_mod.is_india_context(message)

            if route.drugs:
                for d in route.drugs[:2]:  # cap FDA calls per turn
                    ing = d.ingredient or d.query
                    if not ing:
                        continue
                    r = openfda_mod.get_recalls(ing, limit=3)
                    if r.items and not r.rate_limited:
                        recalls_side.append({"drug": ing, "items": r.items[:3]})

                    # CDSCO banned-drug warning for Indian users
                    verdict = india_banned.check(ing)
                    if verdict.get("status") != "ok":
                        india_banned_warnings.append({"drug": ing, **verdict})

            if india_context:
                em = india_emergency()
                # Surface the top three: 112, 14416, 108
                keys = {"unified_emergency", "mental_health_crisis", "ambulance_national"}
                items = [n for n in (em.get("numbers") or []) if n.get("key") in keys]
                india_emergency_side = {"country": em.get("country"), "numbers": items}
        except Exception:
            logger.exception("Drug router side-channel failed; chat continues")

    # Persist the assistant reply with retrieval + risk metadata.
    assistant_meta = {
        "mode": result.get("mode"),
        "risk": result.get("risk"),
        "sources": result.get("sources", []),
        "red_flags": result.get("red_flags", []),
        "next_step": result.get("next_step"),
        "followup_options": result.get("followup_options", []),
        "drug_route": drug_route,
        "fda_recalls": recalls_side,
        "india_banned": india_banned_warnings,
        "india_emergency": india_emergency_side,
        # Phase 11: orchestrator + tool-selection breadcrumbs.
        "tools_tried": result.get("tools_tried", []),
        "reference_source": result.get("reference_source"),
        "orchestrator": result.get("orchestrator"),
    }
    await msg_repo.add(
        conversation_id=conversation_id,
        user_id=user_id,
        role="assistant",
        content=result.get("answer", ""),
        metadata=assistant_meta,
    )
    await conv_repo.touch(conversation_id)

    # Return the agent's full response plus side-channels.
    return {
        **result,
        "conversation_id": conversation_id,
        "drug_route": drug_route,
        "fda_recalls": recalls_side,
        "india_banned": india_banned_warnings,
        "india_emergency": india_emergency_side,
    }


@router.get("/ask/status")
def status():
    try:
        return {
            "ready": True,
            **index_info(),
            "llm_configured": bool(os.getenv("GEMINI_API_KEY")),
        }
    except FileNotFoundError as exc:
        return {"ready": False, "detail": str(exc)}
    except Exception:
        logger.exception("RAG status check failed")
        raise HTTPException(status_code=500, detail="Unable to check chatbot status right now.")


@router.post("/ask", response_model=AskResponse)
def ask_endpoint(request: AskRequest):
    """Public one-shot ask endpoint (no auth, no persistence)."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    try:
        return ask(question)
    except FileNotFoundError:
        logger.exception("RAG knowledge base is unavailable")
        raise HTTPException(status_code=503, detail="The knowledge base is not set up yet.")
    except ValueError:
        logger.exception("RAG knowledge base file is invalid")
        raise HTTPException(status_code=503, detail="The knowledge base file is invalid.")
    except Exception:
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")
