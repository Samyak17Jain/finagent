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
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"

LLMProvider = Literal["groq", "ollama"]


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
    storage_dir: Path = Field(
        default=DEFAULT_STORAGE_DIR,
        description="Directory for local runtime storage (DBs, checkpoints, traces).",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Standard Python logging level.",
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
