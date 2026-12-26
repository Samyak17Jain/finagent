"""Local structured tracing and optional LangSmith integration (Phase 5).

Guarantees:
- LangSmith is strictly **optional** — if disabled or missing a key, FinAgent
  runs normally using local JSONL tracing only.
- Secrets and API keys (Groq, LangSmith, Bearer tokens, etc.) are scrubbed
  recursively before anything is logged or written to disk.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

TRACE_FILENAME = "finagent_traces.jsonl"

# Patterns covering common API key formats and bearer tokens.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gsk_[A-Za-z0-9_-]{12,}"),
    re.compile(r"lsv2_[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
)

_SENSITIVE_KEY_SUBSTRINGS = ("api_key", "apikey", "secret", "password", "token", "authorization")


def _known_secret_values(settings: Settings | None = None) -> list[str]:
    """Collect configured non-empty secret values purely for redaction matching."""
    cfg = settings or get_settings()
    values: list[str] = []
    for candidate in (cfg.groq_api_key, cfg.langsmith_api_key):
        if candidate is not None:
            raw = candidate.get_secret_value().strip()
            if len(raw) >= 6:
                values.append(raw)
    return values


def redact_secrets(value: Any, *, settings: Settings | None = None) -> Any:
    """Recursively scrub known secrets and token-like patterns from trace data."""
    if isinstance(value, str):
        sanitized = value
        for secret in _known_secret_values(settings):
            if secret in sanitized:
                sanitized = sanitized.replace(secret, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            if pattern.groups == 1:
                sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
            else:
                sanitized = pattern.sub("[REDACTED]", sanitized)
        return sanitized

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if any(marker in key_str.lower() for marker in _SENSITIVE_KEY_SUBSTRINGS):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = redact_secrets(v, settings=settings)
        return cleaned

    if isinstance(value, list):
        return [redact_secrets(item, settings=settings) for item in value]

    if isinstance(value, tuple):
        return [redact_secrets(item, settings=settings) for item in value]

    return value


class TraceRecord(BaseModel):
    """Structured local observability record for one agent or workflow run."""

    execution_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    component: str = Field(default="financial_agent")
    agent_input: str
    provider: str = Field(default="unknown")
    model_used: str = Field(default="unknown")
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_outputs: list[Any] = Field(default_factory=list)
    duration_ms: float = Field(ge=0.0)
    errors: list[str] = Field(default_factory=list)
    final_output: str = Field(default="")


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Enable LangSmith env vars only when explicitly opted in with a valid key.

    Returns:
        ``True`` if LangSmith tracing is active, ``False`` otherwise.
    """
    cfg = settings or get_settings()
    if not cfg.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    if cfg.langsmith_api_key is None or not cfg.langsmith_api_key.get_secret_value().strip():
        logger.warning(
            "LANGSMITH_TRACING=true but LANGSMITH_API_KEY is empty; "
            "falling back to local JSONL tracing only."
        )
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key.get_secret_value().strip()
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    logger.info("LangSmith optional tracing enabled for project '%s'.", cfg.langsmith_project)
    return True


class LocalTracer:
    """Append-only local JSONL tracer that never leaks API keys."""

    def __init__(self, traces_dir: Path | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.traces_dir = traces_dir or self._settings.traces_dir
        self.trace_file = self.traces_dir / TRACE_FILENAME

    def record(self, trace: TraceRecord) -> Path:
        """Redact sensitive values and append a single JSON line to disk."""
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        safe_payload = redact_secrets(trace.model_dump(mode="json"), settings=self._settings)
        with self.trace_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")
        logger.debug("Recorded local trace %s -> %s", trace.execution_id, self.trace_file)
        return self.trace_file

    def read_recent(self, limit: int = 10) -> list[TraceRecord]:
        """Load the most recent ``limit`` local trace records (newest first)."""
        if not self.trace_file.exists():
            return []
        lines = [line.strip() for line in self.trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        selected = lines[-limit:] if limit > 0 else lines
        records: list[TraceRecord] = []
        for raw in reversed(selected):
            try:
                records.append(TraceRecord.model_validate_json(raw))
            except Exception as exc:
                logger.warning("Skipping malformed trace line: %s", exc)
        return records
