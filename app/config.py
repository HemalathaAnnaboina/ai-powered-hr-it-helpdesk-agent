"""Centralized Pydantic settings configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from .env and process environment."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # PostgreSQL / Fallback DB
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="helpdesk_db", alias="POSTGRES_DB")
    postgres_user: str = Field(default="helpdesk_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="change_me_in_production", alias="POSTGRES_PASSWORD")
    database_url: str = Field(
        default="postgresql://helpdesk_user:change_me_in_production@localhost:5432/helpdesk_db",
        alias="DATABASE_URL",
    )
    allow_sqlite_fallback: bool = Field(default=True, alias="ALLOW_SQLITE_FALLBACK")
    sqlite_fallback_path: str = Field(
        default=str(PROJECT_ROOT / "data" / "helpdesk_fallback.db"),
        alias="SQLITE_FALLBACK_PATH",
    )

    # MCP Server
    mcp_transport: str = Field(default="stdio", alias="MCP_TRANSPORT")
    mcp_server_module: str = Field(default="app.mcp_server.server", alias="MCP_SERVER_MODULE")

    # RAG / ChromaDB
    policies_dir: str = Field(default=str(PROJECT_ROOT / "data" / "policies"))
    chroma_persist_dir: str = Field(
        default=str(PROJECT_ROOT / "data" / "chroma_db"),
        alias="CHROMA_PERSIST_DIR",
    )
    chroma_collection: str = Field(default="hr_it_policies", alias="CHROMA_COLLECTION")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    rag_top_k: int = Field(default=4, alias="RAG_TOP_K")
    rag_min_relevance_score: float = Field(default=0.36, alias="RAG_MIN_RELEVANCE_SCORE")

    # Voice
    whisper_model_size: str = Field(default="tiny", alias="WHISPER_MODEL_SIZE")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="int8", alias="WHISPER_COMPUTE_TYPE")
    tts_provider: str = Field(default="pyttsx3", alias="TTS_PROVIDER")

    # API / Server
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    backend_url: str = Field(default="http://localhost:8000", alias="BACKEND_URL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Mock Tickets Store
    mock_tickets_path: str = Field(
        default=str(PROJECT_ROOT / "data" / "mock_tickets.json"),
        alias="MOCK_TICKETS_PATH",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
