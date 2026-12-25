"""Central configuration loader for SchemaPilot (pipemedic)."""

import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    """Application settings loaded from environment variables and .env."""

    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/pipemedic",
        )
    )
    llm_provider: str = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini")
    )
    llm_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL")
        or (
            "gpt-4o-mini"
            if os.getenv("LLM_PROVIDER", "gemini").strip().lower() == "openai"
            else "gemini-2.5-flash"
        )
    )
    openai_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    google_api_key: str = Field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", "")
    )
    mcp_transport: str = Field(
        default_factory=lambda: os.getenv("MCP_TRANSPORT", "stdio")
    )
    rag_persist_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT
        / os.getenv("RAG_PERSIST_DIR", ".chroma_db")
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "3"))
    )


def get_settings() -> Settings:
    """Load fresh Settings from environment variables and .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return Settings()


def get_current_database_name() -> str:
    """Extract the active PostgreSQL database name from `DATABASE_URL`."""
    parsed = urlparse(get_settings().database_url)
    db_name = parsed.path.lstrip("/").strip().lower()
    return db_name or "pipemedic"
