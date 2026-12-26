"""Unit tests for Phase 2 Pydantic schemas, reconciliation math, and extraction."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.agents.structured_extractor import (
    extract_transactions_from_text,
    generate_reconciliation_narrative,
)
from app.schemas.financial import (
    Invoice,
    ReconciliationItem,
    ReconciliationNarrative,
    ReconciliationResult,
    Transaction,
    TransactionExtractionResult,
)
from app.tools.invoice_tools import load_validated_invoices
from app.tools.reconciliation_tools import (
    load_validated_transactions,
    reconcile_invoices_and_transactions,
    reconcile_records,
)


class _FakeStructuredRunnable:
    """Minimal stub mimicking ``llm.with_structured_output(Schema)``."""

    def __init__(self, response: object) -> None:
        self._response = response

    def invoke(self, messages: object) -> object:
        return self._response


class _FakeChatModel:
    def __init__(self, response: object) -> None:
        self._response = response
        self.requested_schema = None

    def with_structured_output(self, schema: object) -> _FakeStructuredRunnable:
        self.requested_schema = schema
        return _FakeStructuredRunnable(self._response)


class TestInvoiceSchema:
    def test_valid_invoice_normalizes_and_quantizes(self) -> None:
        inv = Invoice(
            invoice_id=" inv-2001 ",
            vendor="Test Corp",
            category="Software",
            description="License",
            amount="120.5",
            currency="usd",
            status="pending",
            issue_date="2026-12-01",
            due_date="2026-12-31",
        )
        assert inv.invoice_id == "INV-2001"
        assert inv.currency == "USD"
        assert inv.amount == Decimal("120.50")

    def test_rejects_boolean_amount(self) -> None:
        with pytest.raises(ValidationError, match="Boolean value"):
            Invoice(
                invoice_id="INV-2001",
                vendor="Test Corp",
                category="Software",
                description="License",
                amount=True,
                status="pending",
                issue_date=date(2026, 12, 1),
                due_date=date(2026, 12, 31),
            )

    def test_rejects_due_date_before_issue_date(self) -> None:
        with pytest.raises(ValidationError, match="due_date"):
            Invoice(
                invoice_id="INV-2001",
                vendor="Test Corp",
                category="Software",
                description="License",
                amount="50.00",
                status="pending",
                issue_date=date(2026, 12, 15),
                due_date=date(2026, 12, 1),
            )

    def test_paid_invoice_requires_paid_date(self) -> None:
        with pytest.raises(ValidationError, match="paid_date"):
            Invoice(
                invoice_id="INV-2001",
                vendor="Test Corp",
                category="Software",
                description="License",
                amount="50.00",
                status="paid",
                issue_date=date(2026, 12, 1),
                due_date=date(2026, 12, 15),
                paid_date=None,
            )

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            Invoice(
                invoice_id="INV-2001",
                vendor="Test Corp",
                category="Software",
                description="License",
                amount="50.00",
                status="pending",
                issue_date=date(2026, 12, 1),
                due_date=date(2026, 12, 15),
                unexpected="bad",  # type: ignore[call-arg]
            )


class TestTransactionSchema:
    def test_valid_transaction_normalizes_reference(self) -> None:
        txn = Transaction(
            transaction_id="txn-3001",
            date="2026-12-20",
            counterparty="CloudNova",
            description="Wire payment",
            amount="1,250.50",
            currency="usd",
            transaction_type="debit",
            reference_invoice_id=" inv-1001 ",
        )
        assert txn.transaction_id == "TXN-3001"
        assert txn.amount == Decimal("1250.50")
        assert txn.reference_invoice_id == "INV-1001"

    def test_rejects_zero_or_negative_amount(self) -> None:
        for bad in ("0.00", "-10.00"):
            with pytest.raises(ValidationError):
                Transaction(
                    transaction_id="TXN-3001",
                    date=date(2026, 12, 20),
                    counterparty="CloudNova",
                    description="Wire",
                    amount=bad,
                )


class TestReconciliationResultAndEngine:
    def test_sample_datasets_validate_and_reconcile_accurately(self) -> None:
        invoices = load_validated_invoices()
        transactions = load_validated_transactions()
        result = reconcile_records(invoices, transactions, reconciliation_id="REC-TEST")

        assert result.total_invoices_checked == 8
        assert result.total_transactions_checked == 5
        assert result.total_invoice_amount == Decimal("11179.24")
        assert result.total_transaction_amount == Decimal("5925.34")
        assert result.net_difference == Decimal("-5253.90")
        assert result.requires_human_review is True

        statuses_by_pair = {(i.invoice_id, i.transaction_id): i.status for i in result.items}
        assert statuses_by_pair[("INV-1004", "TXN-2001")] == "matched"
        assert statuses_by_pair[("INV-1004", "TXN-2002")] == "duplicate"
        assert statuses_by_pair[("INV-1005", "TXN-2003")] == "matched"
        assert statuses_by_pair[("INV-1002", "TXN-2004")] == "amount_mismatch"
        assert statuses_by_pair[(None, "TXN-2005")] == "unmatched_transaction"
        assert statuses_by_pair[("INV-1001", None)] == "unmatched_invoice"

    def test_model_validator_rejects_bad_item_difference(self) -> None:
        with pytest.raises(ValidationError, match="difference mismatch"):
            ReconciliationItem(
                status="amount_mismatch",
                invoice_id="INV-1002",
                transaction_id="TXN-2004",
                invoice_amount=Decimal("3400.75"),
                transaction_amount=Decimal("3350.75"),
                difference=Decimal("-40.00"),  # intentionally wrong
                notes="Bad LLM math",
            )

    def test_model_validator_rejects_bad_net_difference(self) -> None:
        with pytest.raises(ValidationError, match="net_difference mismatch"):
            ReconciliationResult(
                reconciliation_id="REC-BAD",
                currency="USD",
                items=[],
                total_invoices_checked=0,
                total_transactions_checked=0,
                matched_count=0,
                discrepancy_count=0,
                total_invoice_amount=Decimal("100.00"),
                total_transaction_amount=Decimal("90.00"),
                net_difference=Decimal("0.00"),  # intentionally wrong
                requires_human_review=False,
                summary="Bad totals.",
            )

    def test_mixed_currencies_rejected(self) -> None:
        inv = Invoice(
            invoice_id="INV-1001",
            vendor="EU Vendor",
            category="SaaS",
            description="Test",
            amount="100.00",
            currency="EUR",
            status="pending",
            issue_date=date(2026, 12, 1),
            due_date=date(2026, 12, 31),
        )
        with pytest.raises(ValueError, match="Mixed currencies"):
            reconcile_records([inv], [], currency="USD")

    def test_reconciliation_tool_returns_valid_json_dict(self) -> None:
        payload = reconcile_invoices_and_transactions.invoke({})
        assert "error" not in payload
        validated = ReconciliationResult.model_validate(payload)
        assert validated.matched_count == 2


class TestStructuredExtractor:
    def test_extract_transactions_validates_raw_dict_output(self) -> None:
        fake_llm = _FakeChatModel(
            {
                "transactions": [
                    {
                        "transaction_id": "txn-9001",
                        "date": "2026-12-24",
                        "counterparty": "BrightPath Legal LLP",
                        "description": "Wire for INV-1003",
                        "amount": "875.20",
                        "currency": "usd",
                        "transaction_type": "debit",
                        "reference_invoice_id": "inv-1003",
                    }
                ],
                "unparsed_notes": [],
            }
        )
        result = extract_transactions_from_text("Paid BrightPath $875.20 on 2026-12-24", model=fake_llm)
        assert fake_llm.requested_schema is TransactionExtractionResult
        assert len(result.transactions) == 1
        assert result.transactions[0].transaction_id == "TXN-9001"
        assert result.transactions[0].amount == Decimal("875.20")

    def test_extract_transactions_rejects_empty_text(self) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            extract_transactions_from_text("   ", model=_FakeChatModel({}))

    def test_generate_narrative_validates_output(self) -> None:
        invoices = load_validated_invoices()
        transactions = load_validated_transactions()
        rec = reconcile_records(invoices, transactions, reconciliation_id="REC-NARR")
        fake_llm = _FakeChatModel(
            {
                "executive_summary": "2 matched, 7 discrepancies/open items; review required.",
                "risk_notes": ["TXN-2002 duplicates INV-1004."],
                "recommended_actions": ["Confirm duplicate refund with Apex Office Supplies."],
            }
        )
        narrative = generate_reconciliation_narrative(rec, model=fake_llm)
        assert fake_llm.requested_schema is ReconciliationNarrative
        assert len(narrative.risk_notes) == 1
