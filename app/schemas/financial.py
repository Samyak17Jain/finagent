"""Strict Pydantic v2 schemas for invoices, transactions, and reconciliation.

Key financial-safety invariants enforced here:
- Monetary fields use ``Decimal`` (never raw binary ``float``) and are quantized
  to two decimal places using ``ROUND_HALF_UP``.
- Booleans, NaN, Infinity, and negative/zero amounts are rejected.
- Identifiers (``invoice_id``, ``transaction_id``) and currency codes are
  normalized to uppercase and format-checked.
- ``ReconciliationResult`` validates all counts and totals against its own
  ``items`` list so even an LLM-generated output with bad arithmetic fails
  validation immediately.
"""

from __future__ import annotations

import re
from datetime import date as DateType
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CENT = Decimal("0.01")

_INVOICE_ID_RE = re.compile(r"^[A-Z]{2,10}-\d{1,10}$")
_TXN_ID_RE = re.compile(r"^[A-Z]{2,10}-\d{1,10}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")

InvoiceStatus = Literal["pending", "paid", "overdue", "disputed", "partially_paid"]
TransactionType = Literal["debit", "credit"]
MatchStatus = Literal[
    "matched",
    "amount_mismatch",
    "unmatched_invoice",
    "unmatched_transaction",
    "duplicate",
]


def _parse_money(value: Any, *, allow_negative: bool = False, allow_zero: bool = False) -> Decimal:
    """Parse and quantize a monetary value into a finite two-decimal Decimal."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value '{value}' is not a valid monetary amount.")
    if value is None:
        raise ValueError("Monetary amount cannot be None.")

    raw = value if isinstance(value, Decimal) else str(value).strip().replace(",", "")
    try:
        dec = Decimal(raw)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary amount: {value!r}") from exc

    if not dec.is_finite():
        raise ValueError(f"Non-finite monetary amount is not allowed: {value!r}")
    if not allow_negative and dec < 0:
        raise ValueError(f"Monetary amount cannot be negative: {value!r}")
    if not allow_zero and dec == 0:
        raise ValueError(f"Monetary amount must be greater than zero: {value!r}")

    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


def _normalize_code(value: str, pattern: re.Pattern[str], label: str) -> str:
    """Normalize an identifier to uppercase and validate its format."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    normalized = value.strip().upper()
    if not pattern.match(normalized):
        raise ValueError(f"Invalid {label} format: {value!r}.")
    return normalized


class Invoice(BaseModel):
    """Validated financial invoice record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    invoice_id: str = Field(description="Unique invoice identifier, e.g. INV-1001.")
    vendor: str = Field(min_length=1, description="Vendor or supplier name.")
    category: str = Field(min_length=1, description="Expense category.")
    description: str = Field(min_length=1, description="Short invoice line summary.")
    amount: Decimal = Field(description="Invoice amount quantized to 2 decimal places.")
    currency: str = Field(default="USD", description="ISO 4217 3-letter currency code.")
    status: InvoiceStatus = Field(description="Current invoice lifecycle status.")
    issue_date: DateType = Field(description="Date the invoice was issued (YYYY-MM-DD).")
    due_date: DateType = Field(description="Payment due date (YYYY-MM-DD).")
    paid_date: DateType | None = Field(default=None, description="Date paid, if settled.")

    @field_validator("invoice_id")
    @classmethod
    def _validate_invoice_id(cls, value: str) -> str:
        return _normalize_code(value, _INVOICE_ID_RE, "invoice_id")

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_code(value, _CURRENCY_RE, "currency")

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=False, allow_zero=False)

    @model_validator(mode="after")
    def _validate_dates_and_status(self) -> "Invoice":
        if self.due_date < self.issue_date:
            raise ValueError(
                f"Invoice {self.invoice_id}: due_date ({self.due_date}) "
                f"cannot be earlier than issue_date ({self.issue_date})."
            )
        if self.status == "paid" and self.paid_date is None:
            raise ValueError(
                f"Invoice {self.invoice_id} has status 'paid' but paid_date is missing."
            )
        if self.paid_date is not None and self.paid_date < self.issue_date:
            raise ValueError(
                f"Invoice {self.invoice_id}: paid_date ({self.paid_date}) "
                f"cannot be earlier than issue_date ({self.issue_date})."
            )
        if self.status != "paid" and self.paid_date is not None:
            raise ValueError(
                f"Invoice {self.invoice_id} has status '{self.status}' but paid_date is set."
            )
        return self


class Transaction(BaseModel):
    """Validated bank or payment-ledger transaction record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: str = Field(description="Unique transaction ID, e.g. TXN-2001.")
    date: DateType = Field(description="Posting date of the transaction (YYYY-MM-DD).")
    counterparty: str = Field(min_length=1, description="Payee or sender name.")
    description: str = Field(min_length=1, description="Bank memo or payment description.")
    amount: Decimal = Field(description="Positive transaction amount quantized to 2 decimals.")
    currency: str = Field(default="USD", description="ISO 4217 3-letter currency code.")
    transaction_type: TransactionType = Field(
        default="debit",
        description="'debit' for outgoing payment or 'credit' for incoming refund/deposit.",
    )
    reference_invoice_id: str | None = Field(
        default=None,
        description="Referenced invoice ID if known, e.g. INV-1001.",
    )

    @field_validator("transaction_id")
    @classmethod
    def _validate_transaction_id(cls, value: str) -> str:
        return _normalize_code(value, _TXN_ID_RE, "transaction_id")

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_code(value, _CURRENCY_RE, "currency")

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=False, allow_zero=False)

    @field_validator("reference_invoice_id", mode="before")
    @classmethod
    def _validate_ref_invoice_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return _normalize_code(value, _INVOICE_ID_RE, "reference_invoice_id")


class TransactionExtractionResult(BaseModel):
    """Structured output wrapper returned by the LLM when parsing raw bank text."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(
        default_factory=list,
        description="All financial transactions extracted from the provided text.",
    )
    unparsed_notes: list[str] = Field(
        default_factory=list,
        description="Any ambiguous lines that could not be converted cleanly.",
    )


class ReconciliationItem(BaseModel):
    """Single reconciliation outcome linking an invoice and/or transaction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: MatchStatus = Field(description="Reconciliation classification.")
    invoice_id: str | None = Field(default=None, description="Matched/unmatched invoice ID.")
    transaction_id: str | None = Field(default=None, description="Matched/unmatched transaction ID.")
    invoice_amount: Decimal = Field(default=Decimal("0.00"))
    transaction_amount: Decimal = Field(default=Decimal("0.00"))
    difference: Decimal = Field(
        default=Decimal("0.00"),
        description="Deterministic transaction_amount - invoice_amount.",
    )
    notes: str = Field(default="", description="Human-readable explanation of the outcome.")

    @field_validator("invoice_amount", "transaction_amount", mode="before")
    @classmethod
    def _validate_non_negative_money(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=False, allow_zero=True)

    @field_validator("difference", mode="before")
    @classmethod
    def _validate_signed_money(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=True, allow_zero=True)

    @model_validator(mode="after")
    def _verify_item_math(self) -> "ReconciliationItem":
        if self.invoice_id is None and self.transaction_id is None:
            raise ValueError("ReconciliationItem must reference an invoice_id or transaction_id.")
        expected = (self.transaction_amount - self.invoice_amount).quantize(
            CENT, rounding=ROUND_HALF_UP
        )
        if self.difference != expected:
            raise ValueError(
                f"ReconciliationItem difference mismatch: got {self.difference}, "
                f"expected {expected} (transaction {self.transaction_amount} - "
                f"invoice {self.invoice_amount})."
            )
        return self


class ReconciliationResult(BaseModel):
    """Complete, arithmetically verified reconciliation report."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reconciliation_id: str = Field(min_length=1, description="Run identifier for traceability.")
    currency: str = Field(default="USD", description="ISO 4217 3-letter currency code.")
    items: list[ReconciliationItem] = Field(default_factory=list)
    total_invoices_checked: int = Field(ge=0)
    total_transactions_checked: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    discrepancy_count: int = Field(ge=0)
    total_invoice_amount: Decimal = Field(default=Decimal("0.00"))
    total_transaction_amount: Decimal = Field(default=Decimal("0.00"))
    net_difference: Decimal = Field(default=Decimal("0.00"))
    requires_human_review: bool = Field(
        default=False,
        description="True when any mismatch, duplicate, or unmatched record requires review.",
    )
    summary: str = Field(min_length=1, description="Executive summary of the reconciliation run.")

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_code(value, _CURRENCY_RE, "currency")

    @field_validator("total_invoice_amount", "total_transaction_amount", mode="before")
    @classmethod
    def _validate_totals(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=False, allow_zero=True)

    @field_validator("net_difference", mode="before")
    @classmethod
    def _validate_net_diff(cls, value: Any) -> Decimal:
        return _parse_money(value, allow_negative=True, allow_zero=True)

    @model_validator(mode="after")
    def _verify_aggregates(self) -> "ReconciliationResult":
        """Independently recompute and verify counts and sums from ``items``."""
        actual_matched = sum(1 for item in self.items if item.status == "matched")
        actual_discrepancies = sum(1 for item in self.items if item.status != "matched")
        if self.matched_count != actual_matched:
            raise ValueError(
                f"matched_count mismatch: got {self.matched_count}, expected {actual_matched}."
            )
        if self.discrepancy_count != actual_discrepancies:
            raise ValueError(
                f"discrepancy_count mismatch: got {self.discrepancy_count}, "
                f"expected {actual_discrepancies}."
            )

        expected_net = (self.total_transaction_amount - self.total_invoice_amount).quantize(
            CENT, rounding=ROUND_HALF_UP
        )
        if self.net_difference != expected_net:
            raise ValueError(
                f"net_difference mismatch: got {self.net_difference}, expected {expected_net}."
            )

        expected_review = actual_discrepancies > 0
        if self.requires_human_review != expected_review:
            raise ValueError(
                f"requires_human_review must be {expected_review} when "
                f"discrepancy_count is {actual_discrepancies}."
            )
        return self


class ReconciliationNarrative(BaseModel):
    """Structured LLM-generated commentary separated from deterministic math."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    executive_summary: str = Field(
        min_length=1,
        description="Concise 2-4 sentence summary referencing exact amounts and IDs.",
    )
    risk_notes: list[str] = Field(
        default_factory=list,
        description="Specific discrepancies or duplicates requiring human follow-up.",
    )
    recommended_actions: list[str] = Field(
        default_factory=list,
        description="Concrete next steps for the finance operations team.",
    )
