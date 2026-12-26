"""Structured LLM output helpers using Pydantic validation.

Demonstrates ``model.with_structured_output(Schema)`` in LangChain 1.x while
keeping all financial calculations strictly deterministic in Python:
- ``extract_transactions_from_text()`` converts unstructured bank memos into
  validated ``TransactionExtractionResult`` objects.
- ``generate_reconciliation_narrative()`` asks the LLM ONLY for prose
  commentary (``ReconciliationNarrative``), never for arithmetic.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.financial_agent import build_chat_model
from app.config.settings import LLMProvider, Settings
from app.schemas.financial import (
    ReconciliationNarrative,
    ReconciliationResult,
    TransactionExtractionResult,
)

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a financial data extraction assistant.

Extract every bank/payment transaction mentioned in the user's text into the
requested structured JSON schema.

Rules:
- Preserve exact monetary amounts as positive decimal strings (e.g., "1250.50").
- Never invent missing transaction IDs or invoice IDs; if no invoice ID is
  referenced, set `reference_invoice_id` to null.
- Use ISO dates (YYYY-MM-DD).
- Use `transaction_type` = "debit" for outgoing payments and "credit" for
  refunds/deposits.
- Put any ambiguous or incomplete line into `unparsed_notes`.
"""

NARRATIVE_SYSTEM_PROMPT = """You are a senior financial operations analyst.

Write a concise executive summary, risk notes, and recommended actions based
STRICTLY on the provided verified ReconciliationResult JSON.

Rules:
- Copy amounts and invoice/transaction IDs verbatim. Do NOT recalculate or
  alter any numbers.
- Highlight duplicates, amount mismatches, and unmatched items clearly.
- Keep recommendations practical and read-only/approval-gated (no automatic
  payments).
"""


def extract_transactions_from_text(
    raw_text: str,
    *,
    model: BaseChatModel | None = None,
    settings: Settings | None = None,
    provider_override: LLMProvider | None = None,
) -> TransactionExtractionResult:
    """Extract and validate ``Transaction`` records from unstructured text.

    Raises:
        ValueError: If input text is blank.
        ValidationError: If the model output fails Pydantic schema checks.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Input text for transaction extraction cannot be empty.")

    llm = model or build_chat_model(settings=settings, provider_override=provider_override)
    structured_llm = llm.with_structured_output(TransactionExtractionResult)

    logger.info("Running structured transaction extraction (chars=%d)", len(raw_text))
    output: Any = structured_llm.invoke(
        [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=raw_text.strip()),
        ]
    )

    if isinstance(output, TransactionExtractionResult):
        return output
    # Defensive re-validation in case a provider returns a raw dict.
    return TransactionExtractionResult.model_validate(output)


def generate_reconciliation_narrative(
    result: ReconciliationResult,
    *,
    model: BaseChatModel | None = None,
    settings: Settings | None = None,
    provider_override: LLMProvider | None = None,
) -> ReconciliationNarrative:
    """Generate validated prose commentary from a verified ``ReconciliationResult``."""
    llm = model or build_chat_model(settings=settings, provider_override=provider_override)
    structured_llm = llm.with_structured_output(ReconciliationNarrative)

    logger.info("Generating structured narrative for %s", result.reconciliation_id)
    payload = result.model_dump_json(indent=2)
    output: Any = structured_llm.invoke(
        [
            SystemMessage(content=NARRATIVE_SYSTEM_PROMPT),
            HumanMessage(content=f"Verified reconciliation data:\n{payload}"),
        ]
    )

    if isinstance(output, ReconciliationNarrative):
        return output
    try:
        return ReconciliationNarrative.model_validate(output)
    except ValidationError:
        logger.exception("LLM returned invalid ReconciliationNarrative payload")
        raise
