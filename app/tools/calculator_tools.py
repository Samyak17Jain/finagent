"""Deterministic financial calculation tools.

LLMs should never be trusted to perform financial arithmetic directly because
token-level prediction introduces rounding and summation errors. These tools
use Python's ``decimal.Decimal`` with explicit ``ROUND_HALF_UP`` quantization.
"""

from __future__ import annotations

import logging
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Annotated, Any

from langchain_core.tools import tool
from pydantic import BeforeValidator

logger = logging.getLogger(__name__)

CENT = Decimal("0.01")


def _reject_bool(value: Any) -> Any:
    """Reject booleans before Pydantic lax coercion turns True/False into 1/0."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value '{value}' is not a valid monetary amount.")
    return value


AmountInput = Annotated[float | int | str, BeforeValidator(_reject_bool)]


def _to_decimal(value: float | int | str) -> Decimal:
    """Safely convert a numeric input into a finite Decimal.

    Converting floats via ``str(value)`` avoids binary representation noise
    such as ``Decimal(0.1) == 0.10000000000000000555...``.
    """
    if isinstance(value, bool):
        raise ValueError(f"Boolean value '{value}' is not a valid monetary amount.")
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary amount: {value!r}") from exc

    if not dec.is_finite():
        raise ValueError(f"Non-finite monetary amount is not allowed: {value!r}")
    return dec


def compute_total_decimal(amounts: list[float | int | str]) -> Decimal:
    """Compute an exact monetary sum quantized to two decimal places."""
    if not isinstance(amounts, list):
        raise ValueError("`amounts` must be a list of numbers.")

    total = Decimal("0.00")
    for item in amounts:
        total += _to_decimal(item)
    return total.quantize(CENT, rounding=ROUND_HALF_UP)


@tool
def calculate_total(amounts: list[AmountInput]) -> dict[str, Any]:
    """Deterministically sum a list of monetary amounts using Decimal precision.

    Always use this tool whenever you need to add financial amounts together
    (for example, summing pending invoices or a subset of invoices). Do NOT
    perform mental arithmetic.

    Args:
        amounts: A list of numeric amounts (e.g., [1250.50, 3400.75, 875.20]).

    Returns:
        A dictionary containing the exact ``total`` (formatted string with two
        decimals), ``total_numeric`` (float), ``count`` of items summed, and
        ``normalized_amounts``. If validation fails, returns an ``error`` key.
    """
    logger.info("Tool invoked: calculate_total(count=%s)", len(amounts) if isinstance(amounts, list) else "invalid")

    if not isinstance(amounts, list):
        return {
            "error": "Invalid input: `amounts` must be a list of numeric values.",
            "received_type": type(amounts).__name__,
        }

    if len(amounts) == 0:
        return {
            "count": 0,
            "total": "0.00",
            "total_numeric": 0.0,
            "normalized_amounts": [],
        }

    try:
        normalized = [_to_decimal(value).quantize(CENT, rounding=ROUND_HALF_UP) for value in amounts]
        total = compute_total_decimal(amounts)
    except ValueError as exc:
        logger.warning("calculate_total validation error: %s", exc)
        return {
            "error": str(exc),
            "amounts": amounts,
        }

    return {
        "count": len(normalized),
        "total": f"{total:.2f}",
        "total_numeric": float(total),
        "normalized_amounts": [f"{amt:.2f}" for amt in normalized],
    }
