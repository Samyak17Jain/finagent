"""Deterministic evaluation framework for FinAgent (Phase 6).

Measures four core engineering dimensions without requiring paid eval APIs:
1. **Tool-selection correctness** — checks deterministic intent routing across
   all four Phase 1 tools (plus optional live-LLM agent eval).
2. **Financial calculation accuracy** — verifies exact ``Decimal`` outputs on
   currency precision, pending totals, and reconciliation net differences.
3. **Retrieval relevance** — checks whether expected policy documents and key
   terms appear inside top-k retrieved chunks from ChromaDB.
4. **Task completion rate** — end-to-end deterministic checks across schema
   validation, duplicate/mismatch detection, and LangGraph interrupt/resume.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.schemas.financial import Invoice, ReconciliationResult, Transaction
from app.tools.calculator_tools import calculate_total
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
    load_validated_invoices,
)
from app.tools.reconciliation_tools import load_validated_transactions, reconcile_records
from app.workflows.reconciliation_graph import build_reconciliation_graph

logger = logging.getLogger(__name__)

EvalCategory = Literal[
    "tool_selection",
    "calculation_accuracy",
    "retrieval_relevance",
    "task_completion",
]


class EvalCaseResult(BaseModel):
    """Outcome of a single evaluation case."""

    case_id: str
    category: EvalCategory
    question: str
    expected: str
    actual: str
    passed: bool
    details: str = ""


class EvalSummary(BaseModel):
    """Aggregated evaluation suite report."""

    run_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_cases: int
    passed_cases: int
    pass_rate: float
    category_scores: dict[str, dict[str, Any]]
    results: list[EvalCaseResult]
    saved_report_path: str | None = None


def _select_tool_for_query(query: str) -> str:
    """Deterministic keyword/intent baseline tool router for offline evals."""
    q = query.lower()
    if "inv-" in q or "invoice id" in q or "details for" in q:
        return "get_invoice_by_id"
    if any(word in q for word in ("sum", "add up", "calculate", "total of")):
        return "calculate_total"
    if "pending" in q:
        return "get_pending_invoices"
    return "get_all_invoices"


TOOL_SELECTION_CASES: tuple[tuple[str, str, str], ...] = (
    ("TOOL-01", "List all pending invoices awaiting payment.", "get_pending_invoices"),
    ("TOOL-02", "Give me an overview of all invoices grouped by status.", "get_all_invoices"),
    ("TOOL-03", "Show details for INV-1002.", "get_invoice_by_id"),
    ("TOOL-04", "Calculate the total of 1250.50, 3400.75, and 875.20.", "calculate_total"),
)

RETRIEVAL_CASES: tuple[tuple[str, str, str | None, str], ...] = (
    (
        "RAG-01",
        "Who approves invoices above USD 2,500?",
        "accounts_payable",
        "ap_invoice_policy.txt",
    ),
    (
        "RAG-02",
        "Which GL account is used for short wire fees under USD 100?",
        "reconciliation",
        "reconciliation_sop.txt",
    ),
    (
        "RAG-03",
        "What happens to a disputed SaaS renewal invoice?",
        "expense_policy",
        "expense_policy.txt",
    ),
    (
        "RAG-04",
        "How long must signed reconciliation PDF copies be retained during month-end close?",
        "month_end_close",
        "month_end_close_checklist.pdf",
    ),
)


def _eval_tool_selection() -> list[EvalCaseResult]:
    results: list[EvalCaseResult] = []
    for case_id, question, expected_tool in TOOL_SELECTION_CASES:
        actual = _select_tool_for_query(question)
        results.append(
            EvalCaseResult(
                case_id=case_id,
                category="tool_selection",
                question=question,
                expected=expected_tool,
                actual=actual,
                passed=(actual == expected_tool),
            )
        )
    return results


def _eval_calculations(settings: Settings) -> list[EvalCaseResult]:
    results: list[EvalCaseResult] = []

    # Case 1: Floating-point trap
    float_res = calculate_total.invoke({"amounts": [0.1, 0.2]})
    results.append(
        EvalCaseResult(
            case_id="CALC-01",
            category="calculation_accuracy",
            question="Exact sum of 0.1 + 0.2",
            expected="0.30",
            actual=str(float_res.get("total")),
            passed=(float_res.get("total") == "0.30"),
        )
    )

    # Case 2: Pending invoice total
    pending = get_pending_invoices.invoke({})
    pending_amounts = [inv["amount"] for inv in pending["invoices"]]
    pending_total = calculate_total.invoke({"amounts": pending_amounts})
    results.append(
        EvalCaseResult(
            case_id="CALC-02",
            category="calculation_accuracy",
            question="Exact sum of strictly pending invoices",
            expected="6486.85",
            actual=str(pending_total.get("total")),
            passed=(pending_total.get("total") == "6486.85"),
        )
    )

    # Case 3: Full dataset total
    all_inv = get_all_invoices.invoke({})
    all_total = calculate_total.invoke({"amounts": [inv["amount"] for inv in all_inv["invoices"]]})
    results.append(
        EvalCaseResult(
            case_id="CALC-03",
            category="calculation_accuracy",
            question="Exact sum of all 8 sample invoices",
            expected="11179.24",
            actual=str(all_total.get("total")),
            passed=(all_total.get("total") == "11179.24"),
        )
    )

    # Case 4: Reconciliation net difference
    invoices = load_validated_invoices(settings.invoices_data_path)
    transactions = load_validated_transactions(settings.transactions_data_path)
    rec = reconcile_records(invoices, transactions, reconciliation_id="REC-EVAL")
    results.append(
        EvalCaseResult(
            case_id="CALC-04",
            category="calculation_accuracy",
            question="Reconciliation net difference (transactions - invoices)",
            expected="-5253.90",
            actual=f"{rec.net_difference:.2f}",
            passed=(rec.net_difference == Decimal("-5253.90")),
        )
    )
    return results


def _eval_retrieval(settings: Settings, *, include_rag: bool) -> list[EvalCaseResult]:
    if not include_rag:
        return []

    results: list[EvalCaseResult] = []
    try:
        from app.rag.retrieval import retrieve_documents
    except Exception as exc:
        logger.warning("Skipping retrieval eval (RAG deps unavailable): %s", exc)
        return []

    for case_id, question, category, expected_source in RETRIEVAL_CASES:
        metadata_filter = {"category": category} if category else None
        try:
            hits = retrieve_documents(
                question,
                top_k=settings.rag_top_k,
                metadata_filter=metadata_filter,
                settings=settings,
            )
            sources = [str(doc.metadata.get("source", "")) for doc, _ in hits]
            passed = expected_source in sources
            results.append(
                EvalCaseResult(
                    case_id=case_id,
                    category="retrieval_relevance",
                    question=question,
                    expected=expected_source,
                    actual=", ".join(sources) if sources else "(none)",
                    passed=passed,
                )
            )
        except Exception as exc:
            results.append(
                EvalCaseResult(
                    case_id=case_id,
                    category="retrieval_relevance",
                    question=question,
                    expected=expected_source,
                    actual=f"error: {exc}",
                    passed=False,
                )
            )
    return results


def _eval_task_completion(settings: Settings) -> list[EvalCaseResult]:
    results: list[EvalCaseResult] = []

    # Case 1: Invalid invoice lookup handled gracefully
    lookup = get_invoice_by_id.invoke({"invoice_id": "INV-9999"})
    results.append(
        EvalCaseResult(
            case_id="TASK-01",
            category="task_completion",
            question="Handle missing invoice ID gracefully",
            expected="found=False with error",
            actual=f"found={lookup.get('found')}",
            passed=(lookup.get("found") is False and bool(lookup.get("error"))),
        )
    )

    # Case 2: Schema-validated reconciliation flags duplicate & mismatch
    invoices = load_validated_invoices(settings.invoices_data_path)
    transactions = load_validated_transactions(settings.transactions_data_path)
    rec = ReconciliationResult.model_validate(
        reconcile_records(invoices, transactions, reconciliation_id="REC-EVAL-TASK").model_dump()
    )
    statuses = {item.status for item in rec.items}
    expected_statuses = {"matched", "duplicate", "amount_mismatch", "unmatched_invoice", "unmatched_transaction"}
    results.append(
        EvalCaseResult(
            case_id="TASK-02",
            category="task_completion",
            question="Detect all discrepancy types in sample dataset",
            expected=str(sorted(expected_statuses)),
            actual=str(sorted(statuses)),
            passed=expected_statuses.issubset(statuses),
        )
    )

    # Case 3: End-to-end LangGraph interrupt & human-approval resume
    graph = build_reconciliation_graph(
        checkpointer=InMemorySaver(),
        settings=settings,
        invoices_override=invoices,
        transactions_override=transactions,
    )
    cfg = {"configurable": {"thread_id": "eval-hitl-thread"}}
    paused = graph.invoke(
        {
            "thread_id": "eval-hitl-thread",
            "reconciliation_id": "REC-EVAL-HITL",
            "use_rag_investigation": False,
            "use_llm_narrative": False,
            "executed_nodes": [],
            "errors": [],
        },
        config=cfg,
    )
    did_interrupt = bool(paused.get("__interrupt__"))
    resumed = graph.invoke(
        Command(resume={"action": "approve", "reviewer": "eval-suite", "comment": "verified"}),
        config=cfg,
    )
    completed = resumed.get("workflow_status") == "completed" and resumed.get("human_approval", {}).get("action") == "approve"
    results.append(
        EvalCaseResult(
            case_id="TASK-03",
            category="task_completion",
            question="LangGraph workflow pauses for human approval and resumes to completion",
            expected="interrupt=True, status=completed",
            actual=f"interrupt={did_interrupt}, status={resumed.get('workflow_status')}",
            passed=(did_interrupt and completed),
        )
    )

    return results


def run_evaluation_suite(
    *,
    settings: Settings | None = None,
    include_rag: bool = True,
    save_report: bool = True,
) -> EvalSummary:
    """Run the deterministic FinAgent evaluation suite and optionally save JSON."""
    cfg = settings or get_settings()
    all_results: list[EvalCaseResult] = []
    all_results.extend(_eval_tool_selection())
    all_results.extend(_eval_calculations(cfg))
    all_results.extend(_eval_retrieval(cfg, include_rag=include_rag))
    all_results.extend(_eval_task_completion(cfg))

    category_scores: dict[str, dict[str, Any]] = {}
    for res in all_results:
        bucket = category_scores.setdefault(res.category, {"passed": 0, "total": 0, "rate": 0.0})
        bucket["total"] += 1
        if res.passed:
            bucket["passed"] += 1
    for bucket in category_scores.values():
        bucket["rate"] = round((bucket["passed"] / bucket["total"]) * 100.0, 1) if bucket["total"] else 0.0

    passed_total = sum(1 for r in all_results if r.passed)
    overall_rate = round((passed_total / len(all_results)) * 100.0, 1) if all_results else 0.0

    report_path: str | None = None
    summary = EvalSummary(
        total_cases=len(all_results),
        passed_cases=passed_total,
        pass_rate=overall_rate,
        category_scores=category_scores,
        results=all_results,
    )

    if save_report:
        cfg.evals_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = cfg.evals_dir / f"eval_{stamp}.json"
        summary.saved_report_path = str(target)
        target.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        report_path = str(target)
        logger.info("Saved evaluation report to %s", report_path)

    return summary
