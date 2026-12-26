"""Centralized application settings validated with Pydantic.

All secrets and runtime switches are loaded from environment variables (and
an optional local ``.env`` file). No API keys are ever hardcoded here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: finagent/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVOICES_PATH = PROJECT_ROOT / "app" / "data" / "sample_invoices.json"
DEFAULT_TRANSACTIONS_PATH = PROJECT_ROOT / "app" / "data" / "sample_transactions.json"
DEFAULT_KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "app" / "data" / "knowledge_base"
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"
DEFAULT_CHROMA_DIR = DEFAULT_STORAGE_DIR / "chroma_db"
DEFAULT_CHECKPOINTS_DB = DEFAULT_STORAGE_DIR / "checkpoints.db"
DEFAULT_TRACES_DIR = DEFAULT_STORAGE_DIR / "traces"
DEFAULT_REPORTS_DIR = DEFAULT_STORAGE_DIR / "reports"
DEFAULT_EVALS_DIR = DEFAULT_STORAGE_DIR / "evaluations"

LLMProvider = Literal["groq", "ollama"]
VectorStoreBackend = Literal["chroma", "pgvector"]


class Settings(BaseSettings):
    """Typed, validated configuration for FinAgent."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider selection
    llm_provider: LLMProvider = Field(
        default="groq",
        description='Active LLM backend: "groq" (cloud free tier) or "ollama" (local).',
    )

    # Groq settings (free tier API)
    groq_api_key: SecretStr | None = Field(
        default=None,
        description="Groq API key loaded from GROQ_API_KEY env var.",
    )
    groq_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Groq model ID supporting local tool calling.",
    )

    # Ollama settings (local)
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for a locally running Ollama server.",
    )
    ollama_model: str = Field(
        default="qwen3:8b",
        description="Ollama model tag with native tool-calling support.",
    )

    # Generation settings
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0.0 recommended for deterministic tool calls).",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Automatic retry count for transient LLM API errors.",
    )

    # Data & logging paths
    invoices_data_path: Path = Field(
        default=DEFAULT_INVOICES_PATH,
        description="Path to the fictional sample invoices JSON file.",
    )
    transactions_data_path: Path = Field(
        default=DEFAULT_TRANSACTIONS_PATH,
        description="Path to the fictional sample bank transactions JSON file.",
    )
    storage_dir: Path = Field(
        default=DEFAULT_STORAGE_DIR,
        description="Directory for local runtime storage (DBs, checkpoints, traces).",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Standard Python logging level.",
    )

    # RAG & Vector Store settings (Phase 3 — 100% local & free)
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Local sentence-transformers model name for embeddings.",
    )
    vector_store_backend: VectorStoreBackend = Field(
        default="chroma",
        description='Vector DB backend: "chroma" (local) or "pgvector" (future extension).',
    )
    rag_knowledge_base_dir: Path = Field(
        default=DEFAULT_KNOWLEDGE_BASE_DIR,
        description="Directory containing PDF/TXT accounting policy documents.",
    )
    chroma_persist_dir: Path = Field(
        default=DEFAULT_CHROMA_DIR,
        description="Local directory for persistent ChromaDB storage.",
    )
    chroma_collection_name: str = Field(
        default="finagent_knowledge_base",
        description="ChromaDB collection name for accounting documents.",
    )
    rag_chunk_size: int = Field(
        default=500,
        ge=100,
        le=4000,
        description="Character chunk size for RecursiveCharacterTextSplitter.",
    )
    rag_chunk_overlap: int = Field(
        default=80,
        ge=0,
        le=1000,
        description="Character overlap between consecutive chunks.",
    )
    rag_top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Default number of top similar chunks retrieved per query.",
    )
    pgvector_connection_url: str | None = Field(
        default=None,
        description="Optional PostgreSQL + pgvector DSN for future production migration.",
    )

    # Workflow persistence, observability & evaluation storage (Phases 4–6)
    checkpoints_db_path: Path = Field(
        default=DEFAULT_CHECKPOINTS_DB,
        description="SQLite database path for persistent LangGraph checkpoints.",
    )
    traces_dir: Path = Field(
        default=DEFAULT_TRACES_DIR,
        description="Directory for local JSONL execution traces.",
    )
    reports_dir: Path = Field(
        default=DEFAULT_REPORTS_DIR,
        description="Directory for saved reconciliation reports.",
    )
    evals_dir: Path = Field(
        default=DEFAULT_EVALS_DIR,
        description="Directory for saved evaluation suite reports.",
    )

    # Optional LangSmith settings (used in Phase 5; never required)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: SecretStr | None = Field(default=None)
    langsmith_project: str = Field(default="finagent")

    @model_validator(mode="after")
    def _validate_api_key_placeholder(self) -> "Settings":
        """Treat empty or placeholder API keys as missing."""
        if self.groq_api_key is not None:
            raw = self.groq_api_key.get_secret_value().strip()
            if not raw or raw.lower().startswith("your_"):
                self.groq_api_key = None
        return self

    def active_model_name(self) -> str:
        """Return the active model identifier for the configured provider."""
        if self.llm_provider == "groq":
            return self.groq_model
        return self.ollama_model

    def require_groq_api_key(self) -> str:
        """Return the Groq API key string or raise a clear configuration error."""
        if self.groq_api_key is None:
            raise ValueError(
                "GROQ_API_KEY is missing or still set to a placeholder. "
                "Copy .env.example to .env and add your free Groq API key from "
                "https://console.groq.com/keys, or set LLM_PROVIDER=ollama to run locally."
            )
        return self.groq_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
