"""Read-only invoice lookup tools backed by the local fictional JSON dataset.

Keeping tool access strictly read-only ensures the LLM can never mutate
financial records or execute unrestricted database operations.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from pydantic import ValidationError

from app.config.settings import get_settings
from app.schemas.financial import Invoice

logger = logging.getLogger(__name__)

_INVOICE_ID_PATTERN = re.compile(r"^[A-Z]{2,10}-\d{1,10}$")


def load_validated_invoices(data_path: Path | None = None) -> list[Invoice]:
    """Load and Pydantic-validate fictional invoice records from JSON."""
    path = data_path or get_settings().invoices_data_path
    if not path.exists():
        raise FileNotFoundError(f"Invoice dataset not found at: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of invoices in {path}, got {type(data).__name__}.")

    return [Invoice.model_validate(item) for item in data]


def _load_invoices(data_path: Path | None = None) -> list[dict[str, Any]]:
    """Load validated invoices serialized as JSON-safe dictionaries."""
    return [inv.model_dump(mode="json") for inv in load_validated_invoices(data_path)]


@tool
def get_all_invoices() -> dict[str, Any]:
    """Retrieve all invoices in the system regardless of status.

    Statuses may include: ``pending``, ``overdue``, ``paid``, or ``disputed``.
    Use this tool when the user asks for an overview of all invoices, paid
    invoices, overdue invoices, disputed invoices, or vendor breakdowns.
    """
    logger.info("Tool invoked: get_all_invoices()")
    try:
        invoices = _load_invoices()
    except (FileNotFoundError, json.JSONDecodeError, ValueError, ValidationError) as exc:
        logger.error("Failed to load invoices: %s", exc)
        return {"error": f"Unable to load invoice dataset: {exc}"}

    status_counts: dict[str, int] = {}
    for inv in invoices:
        status = str(inv.get("status", "unknown")).lower()
        status_counts[status] = status_counts.get(status, 0) + 1

    return {
        "count": len(invoices),
        "status_counts": status_counts,
        "invoices": invoices,
    }


@tool
def get_pending_invoices() -> dict[str, Any]:
    """Retrieve all invoices whose status is strictly ``pending``.

    Note: ``overdue`` and ``disputed`` invoices are NOT included here; call
    ``get_all_invoices()`` if you need to check overdue or disputed items as well.
    """
    logger.info("Tool invoked: get_pending_invoices()")
    try:
        invoices = _load_invoices()
    except (FileNotFoundError, json.JSONDecodeError, ValueError, ValidationError) as exc:
        logger.error("Failed to load invoices: %s", exc)
        return {"error": f"Unable to load invoice dataset: {exc}"}

    pending = [inv for inv in invoices if str(inv.get("status", "")).lower() == "pending"]
    return {
        "count": len(pending),
        "status_filter": "pending",
        "invoices": pending,
    }


@tool
def get_invoice_by_id(invoice_id: str) -> dict[str, Any]:
    """Retrieve a single invoice by its unique invoice ID (case-insensitive).

    Args:
        invoice_id: Invoice identifier such as ``INV-1001``.

    Returns:
        A dictionary with ``found: True`` and the ``invoice`` record, or
        ``found: False`` with a clear error message if the ID is invalid or
        does not exist.
    """
    logger.info("Tool invoked: get_invoice_by_id(invoice_id=%r)", invoice_id)

    if not isinstance(invoice_id, str) or not invoice_id.strip():
        return {
            "found": False,
            "error": "Invoice ID must be a non-empty string (example: 'INV-1001').",
        }

    normalized_id = invoice_id.strip().upper()
    if not _INVOICE_ID_PATTERN.match(normalized_id):
        return {
            "found": False,
            "invoice_id": invoice_id,
            "error": (
                f"Invalid invoice ID format: '{invoice_id}'. "
                "Expected format like 'INV-1001'."
            ),
        }

    try:
        invoices = _load_invoices()
    except (FileNotFoundError, json.JSONDecodeError, ValueError, ValidationError) as exc:
        logger.error("Failed to load invoices: %s", exc)
        return {"found": False, "error": f"Unable to load invoice dataset: {exc}"}

    for inv in invoices:
        if str(inv.get("invoice_id", "")).upper() == normalized_id:
            return {"found": True, "invoice": inv}

    return {
        "found": False,
        "invoice_id": normalized_id,
        "error": f"No invoice found with ID '{normalized_id}'.",
    }
