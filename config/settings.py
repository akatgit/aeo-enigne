"""
AEO Content Enrichment Engine — application settings.

Loads configuration from a `.env` file (see `.env.example` for the full list of
keys) using pydantic-settings. Import the module-level `settings` singleton
rather than instantiating `Settings` directly elsewhere in the codebase.
"""
from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application configuration sourced from environment
    variables / `.env`. Field names map 1:1 to the keys in `.env.example`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── LLM Provider ──
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None

    # LLM model for processing nodes
    LLM_MODEL: str = "gpt-4o"
    # LLM model for the guardrail judge (can be cheaper/faster)
    GUARDRAIL_LLM_MODEL: str = "gpt-4o-mini"

    # ── Embeddings ──
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 1536

    # ── Vector Store ──
    VECTOR_STORE: Literal["chroma", "pinecone", "weaviate"] = "chroma"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    PINECONE_API_KEY: Optional[str] = None
    PINECONE_INDEX_NAME: Optional[str] = None

    # ── Database ──
    DATABASE_URL: str = "sqlite:///./data/aeo_engine.db"

    # ── API Server ──
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ── Guardrail Config ──
    MAX_RETRY_COUNT: int = 1
    SENTIMENT_NEGATIVE_THRESHOLD: float = 0.3

    TEMPERATURE: float = 0.0


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor — construct once, reuse everywhere."""
    return Settings()


settings = get_settings()
