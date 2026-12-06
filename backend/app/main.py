"""Main FastAPI application for the AI Medical Chatbot."""

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.drugs import router as drugs_router
from app.api.history import router as history_router
from app.api.india import router as india_router
from app.api.medication import router as medication_router
from app.api.nearby import router as nearby_router
from app.core.config import get_settings
from app.db.mongo import connect, disconnect

logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await connect()
    except Exception:
        logger.exception("MongoDB connection failed on startup; endpoints that need Mongo will 503.")
    yield
    await disconnect()


settings = get_settings()

app = FastAPI(
    title="AI Medical Chatbot API",
    description="Hybrid RAG medical Q&A with user accounts and persistent chat history.",
    version="4.0",
    lifespan=lifespan,
)

_extra_origins = [settings.frontend_url.strip().rstrip("/")] if settings.frontend_url else []

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        *_extra_origins,
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(auth_router)
app.include_router(history_router)
app.include_router(medication_router)
app.include_router(nearby_router)
app.include_router(drugs_router)
app.include_router(india_router)

if settings.enable_rag:
    from app.rag.api import router as rag_router
    app.include_router(rag_router)


@app.get("/")
def root():
    return {
        "message": "AI Medical Chatbot API is running.",
        "architecture": "Hybrid RAG + MongoDB + JWT auth",
        "version": app.version,
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}
