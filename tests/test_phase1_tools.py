"""Unit tests for Phase 1 tools, settings validation, and agent utilities."""

from __future__ import annotations

from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from app.agents.financial_agent import _extract_tool_trace, get_phase1_tools, run_agent_query
from app.config.settings import Settings
from app.tools.calculator_tools import calculate_total, compute_total_decimal
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
)


class TestInvoiceTools:
    def test_get_all_invoices_returns_full_dataset(self) -> None:
        result = get_all_invoices.invoke({})
        assert "error" not in result
        assert result["count"] == 8
        assert result["status_counts"] == {
            "pending": 4,
            "paid": 2,
            "overdue": 1,
            "disputed": 1,
        }

    def test_get_pending_invoices_filters_strictly_pending(self) -> None:
        result = get_pending_invoices.invoke({})
        assert "error" not in result
        assert result["count"] == 4
        assert all(inv["status"] == "pending" for inv in result["invoices"])
        ids = {inv["invoice_id"] for inv in result["invoices"]}
        assert ids == {"INV-1001", "INV-1002", "INV-1003", "INV-1008"}

    def test_get_invoice_by_id_case_insensitive(self) -> None:
        result = get_invoice_by_id.invoke({"invoice_id": "  inv-1002 "})
        assert result["found"] is True
        assert result["invoice"]["invoice_id"] == "INV-1002"
        assert result["invoice"]["vendor"] == "Northwind Logistics Corp"

    def test_get_invoice_by_id_not_found(self) -> None:
        result = get_invoice_by_id.invoke({"invoice_id": "INV-9999"})
        assert result["found"] is False
        assert "No invoice found" in result["error"]

    @pytest.mark.parametrize("bad_id", ["", "   ", "INVALID", "INV-12; DROP TABLE"])
    def test_get_invoice_by_id_rejects_malformed_ids(self, bad_id: str) -> None:
        result = get_invoice_by_id.invoke({"invoice_id": bad_id})
        assert result["found"] is False
        assert "error" in result


class TestCalculatorTool:
    def test_pending_invoice_total_exact(self) -> None:
        pending = get_pending_invoices.invoke({})
        amounts = [inv["amount"] for inv in pending["invoices"]]
        result = calculate_total.invoke({"amounts": amounts})
        assert result["total"] == "6486.85"
        assert result["count"] == 4

    def test_avoids_floating_point_drift(self) -> None:
        # In IEEE-754 float: 0.1 + 0.2 == 0.30000000000000004
        result = calculate_total.invoke({"amounts": [0.1, 0.2]})
        assert result["total"] == "0.30"
        assert compute_total_decimal([0.1, 0.2]) == Decimal("0.30")

    def test_empty_list_returns_zero(self) -> None:
        result = calculate_total.invoke({"amounts": []})
        assert result["total"] == "0.00"
        assert result["count"] == 0

    def test_invalid_amount_returns_error(self) -> None:
        result = calculate_total.invoke({"amounts": [100.0, "abc"]})
        assert "error" in result

    def test_boolean_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Boolean value"):
            calculate_total.invoke({"amounts": [True, 10]})
        with pytest.raises(ValueError, match="Boolean value"):
            compute_total_decimal([True, 10])

    def test_non_finite_rejected(self) -> None:
        result = calculate_total.invoke({"amounts": ["NaN"]})
        assert "error" in result


class TestConfigAndAgentHelpers:
    def test_placeholder_groq_key_treated_as_missing(self) -> None:
        cfg = Settings(_env_file=None, groq_api_key="your_groq_api_key_here")
        assert cfg.groq_api_key is None
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            cfg.require_groq_api_key()

    def test_active_model_switches_with_provider(self) -> None:
        groq_cfg = Settings(_env_file=None, llm_provider="groq")
        ollama_cfg = Settings(_env_file=None, llm_provider="ollama")
        assert groq_cfg.active_model_name() == groq_cfg.groq_model
        assert ollama_cfg.active_model_name() == ollama_cfg.ollama_model

    def test_all_four_phase1_tools_registered(self) -> None:
        names = {t.name for t in get_phase1_tools()}
        assert names == {
            "get_pending_invoices",
            "get_all_invoices",
            "calculate_total",
            "get_invoice_by_id",
        }

    def test_extract_tool_trace_pairs_calls_and_outputs(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "get_pending_invoices", "args": {}}],
            ),
            ToolMessage(content='{"count": 4}', tool_call_id="call_1"),
            AIMessage(content="There are 4 pending invoices."),
        ]
        trace = _extract_tool_trace(messages)
        assert len(trace) == 1
        assert trace[0]["name"] == "get_pending_invoices"
        assert trace[0]["output"] == '{"count": 4}'

    def test_run_agent_query_handles_empty_input(self) -> None:
        result = run_agent_query(agent=object(), query="   ")
        assert result["error"] == "empty_query"
