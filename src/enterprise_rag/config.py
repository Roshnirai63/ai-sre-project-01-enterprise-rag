"""Application configuration.

All settings load from environment variables (or a local .env file) via
pydantic-settings. Secrets are never hardcoded — see .env.example for the
full list of supported variables.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # --- Service ---
    app_name: str = "enterprise-rag"
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # --- Anthropic (generation) ---
    anthropic_api_key: str = Field(default="")
    generation_model: str = Field(default="claude-sonnet-4-6")
    max_output_tokens: int = Field(default=1024)

    # --- Voyage AI (embeddings) ---
    voyage_api_key: str = Field(default="")
    embedding_model: str = Field(default="voyage-3")
    embedding_dimension: int = Field(default=1024)

    # --- Qdrant (vector store) ---
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="enterprise_rag")

    # --- Ingestion / retrieval defaults ---
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=120)
    top_k: int = Field(default=5)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
