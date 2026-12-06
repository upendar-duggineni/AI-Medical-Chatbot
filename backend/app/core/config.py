"""Centralized settings loaded from .env via pydantic-settings."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Mongo ---
    mongo_url: str = "mongodb://localhost:27017"
    mongo_db: str = "medchat"

    # --- JWT ---
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_ttl_min: int = 30
    jwt_refresh_ttl_days: int = 14

    # --- CORS ---
    frontend_url: str = ""

    # --- RAG flag kept here for a single source of truth ---
    enable_rag: bool = True

    # --- Gemini (LLM + embeddings) ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # --- Pinecone ---
    pinecone_api_key: str = ""
    pinecone_index: str = "medchat-medlineplus"
    pinecone_namespace: str = ""
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    # text-embedding-004 is 768-dim; MiniLM fallback is 384-dim.
    embedding_dim: int = 768

    @property
    def pinecone_enabled(self) -> bool:
        return bool(self.pinecone_api_key and self.gemini_api_key)

    # --- Drug knowledge sources (Phase 7) ---
    enable_drug_rag: bool = True
    rxnorm_base_url: str = "https://rxnav.nlm.nih.gov/REST"
    dailymed_base_url: str = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
    openfda_base_url: str = "https://api.fda.gov/drug"
    dailymed_top_n: int = 500
    drug_cache_dir: str = "data/drug_cache"
    pinecone_namespace_medlineplus_drugs: str = "medlineplus-drugs"
    pinecone_namespace_dailymed_labels: str = "dailymed-labels"
    pinecone_namespace_who_factsheets: str = "who-factsheets"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
