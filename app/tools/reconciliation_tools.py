"""Deterministic invoice-to-transaction reconciliation logic.

All matching, duplicate detection, and monetary arithmetic run strictly in
Python using ``decimal.Decimal`` and return a Pydantic-validated
``ReconciliationResult``. The LLM is never trusted to compute totals or diffs.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from pydantic import ValidationError

from app.config.settings import get_settings
from app.schemas.financial import (
    CENT,
    Invoice,
    ReconciliationItem,
    ReconciliationResult,
    Transaction,
)
from app.tools.invoice_tools import load_validated_invoices

logger = logging.getLogger(__name__)


def load_validated_transactions(data_path: Path | None = None) -> list[Transaction]:
    """Load and Pydantic-validate fictional bank transactions from JSON."""
    path = data_path or get_settings().transactions_data_path
    if not path.exists():
        raise FileNotFoundError(f"Transaction dataset not found at: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON list of transactions in {path}, got {type(data).__name__}."
        )

    return [Transaction.model_validate(item) for item in data]


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def reconcile_records(
    invoices: list[Invoice],
    transactions: list[Transaction],
    *,
    reconciliation_id: str | None = None,
    currency: str = "USD",
) -> ReconciliationResult:
    """Deterministically reconcile validated invoices against bank transactions.

    Rules:
    - Each transaction referencing an invoice ID is grouped with that invoice.
    - The first transaction for an invoice is compared for exact amount match
      (``matched`` vs ``amount_mismatch``).
    - Any subsequent transaction referencing the same invoice ID is flagged as
      ``duplicate`` (never silently summed or auto-approved).
    - Transactions with no matching invoice record are flagged as
      ``unmatched_transaction``.
    - Invoices with zero referencing transactions are flagged as
      ``unmatched_invoice``.
    """
    run_id = reconciliation_id or f"REC-{uuid.uuid4().hex[:8].upper()}"

    # Guard against mixing currencies silently in Phase 2.
    bad_currencies = {
        *(inv.currency for inv in invoices if inv.currency != currency.upper()),
        *(txn.currency for txn in transactions if txn.currency != currency.upper()),
    }
    if bad_currencies:
        raise ValueError(
            f"Mixed currencies detected ({sorted(bad_currencies)} vs {currency.upper()}). "
            "Convert currencies explicitly before reconciling."
        )

    invoices_by_id: dict[str, Invoice] = {inv.invoice_id: inv for inv in invoices}
    txns_by_invoice: dict[str, list[Transaction]] = defaultdict(list)
    orphan_txns: list[Transaction] = []

    for txn in sorted(transactions, key=lambda t: (t.date, t.transaction_id)):
        ref = txn.reference_invoice_id
        if ref and ref in invoices_by_id:
            txns_by_invoice[ref].append(txn)
        else:
            orphan_txns.append(txn)

    items: list[ReconciliationItem] = []

    for inv in sorted(invoices, key=lambda i: i.invoice_id):
        linked = txns_by_invoice.get(inv.invoice_id, [])
        if not linked:
            items.append(
                ReconciliationItem(
                    status="unmatched_invoice",
                    invoice_id=inv.invoice_id,
                    transaction_id=None,
                    invoice_amount=inv.amount,
                    transaction_amount=Decimal("0.00"),
                    difference=_quantize(Decimal("0.00") - inv.amount),
                    notes=f"No transaction found for {inv.invoice_id} (status: {inv.status}).",
                )
            )
            continue

        primary = linked[0]
        diff = _quantize(primary.amount - inv.amount)
        if diff == Decimal("0.00"):
            items.append(
                ReconciliationItem(
                    status="matched",
                    invoice_id=inv.invoice_id,
                    transaction_id=primary.transaction_id,
                    invoice_amount=inv.amount,
                    transaction_amount=primary.amount,
                    difference=diff,
                    notes=f"Exact match between {inv.invoice_id} and {primary.transaction_id}.",
                )
            )
        else:
            items.append(
                ReconciliationItem(
                    status="amount_mismatch",
                    invoice_id=inv.invoice_id,
                    transaction_id=primary.transaction_id,
                    invoice_amount=inv.amount,
                    transaction_amount=primary.amount,
                    difference=diff,
                    notes=(
                        f"Amount mismatch for {inv.invoice_id}: paid {currency.upper()} "
                        f"{primary.amount:.2f} vs billed {currency.upper()} {inv.amount:.2f} "
                        f"(diff {diff:+.2f})."
                    ),
                )
            )

        for dup in linked[1:]:
            items.append(
                ReconciliationItem(
                    status="duplicate",
                    invoice_id=inv.invoice_id,
                    transaction_id=dup.transaction_id,
                    invoice_amount=Decimal("0.00"),
                    transaction_amount=dup.amount,
                    difference=_quantize(dup.amount),
                    notes=(
                        f"Possible duplicate payment {dup.transaction_id} "
                        f"({currency.upper()} {dup.amount:.2f}) referencing {inv.invoice_id}; "
                        f"already matched to {primary.transaction_id}."
                    ),
                )
            )

    for txn in orphan_txns:
        ref_note = (
            f" (referenced unknown invoice {txn.reference_invoice_id})"
            if txn.reference_invoice_id
            else " (no invoice reference)"
        )
        items.append(
            ReconciliationItem(
                status="unmatched_transaction",
                invoice_id=txn.reference_invoice_id,
                transaction_id=txn.transaction_id,
                invoice_amount=Decimal("0.00"),
                transaction_amount=txn.amount,
                difference=_quantize(txn.amount),
                notes=(
                    f"Transaction {txn.transaction_id} to {txn.counterparty} "
                    f"({currency.upper()} {txn.amount:.2f}) has no matching invoice{ref_note}."
                ),
            )
        )

    total_inv = _quantize(sum((inv.amount for inv in invoices), Decimal("0.00")))
    total_txn = _quantize(sum((txn.amount for txn in transactions), Decimal("0.00")))
    net_diff = _quantize(total_txn - total_inv)
    matched_count = sum(1 for item in items if item.status == "matched")
    discrepancy_count = sum(1 for item in items if item.status != "matched")

    summary = (
        f"Reconciled {len(invoices)} invoices ({currency.upper()} {total_inv:.2f}) "
        f"against {len(transactions)} transactions ({currency.upper()} {total_txn:.2f}): "
        f"{matched_count} matched, {discrepancy_count} discrepancies/open items, "
        f"net difference {currency.upper()} {net_diff:+.2f}."
    )

    return ReconciliationResult(
        reconciliation_id=run_id,
        currency=currency.upper(),
        items=items,
        total_invoices_checked=len(invoices),
        total_transactions_checked=len(transactions),
        matched_count=matched_count,
        discrepancy_count=discrepancy_count,
        total_invoice_amount=total_inv,
        total_transaction_amount=total_txn,
        net_difference=net_diff,
        requires_human_review=discrepancy_count > 0,
        summary=summary,
    )


@tool
def reconcile_invoices_and_transactions() -> dict[str, Any]:
    """Run deterministic reconciliation between stored invoices and transactions.

    Returns a validated ``ReconciliationResult`` serialized as JSON, including
    exact matches, amount mismatches, duplicate payments, unmatched records,
    and Decimal-verified totals.
    """
    logger.info("Tool invoked: reconcile_invoices_and_transactions()")
    try:
        invoices = load_validated_invoices()
        transactions = load_validated_transactions()
        result = reconcile_records(invoices, transactions)
    except (FileNotFoundError, json.JSONDecodeError, ValueError, ValidationError) as exc:
        logger.error("Reconciliation failed: %s", exc)
        return {"error": f"Reconciliation failed: {exc}"}

    return result.model_dump(mode="json")
