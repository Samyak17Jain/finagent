"""Stateful financial reconciliation workflow built with LangGraph (Phase 4).

Graph topology::

    START -> extract_transactions -> retrieve_invoices -> match_transactions
                                                              |
                     +--- (discrepancy_count > 0) ----------->+---> generate_report -> END
                     |                                        ^
                     v                                        |
         investigate_discrepancies -> request_human_approval -+
                                      (LangGraph interrupt / resume)

Key features:
- Genuine multi-node ``StateGraph`` with ``TypedDict`` state.
- Deterministic Python ``Decimal`` matching and discrepancy calculation.
- Optional read-only policy lookup via the Phase 3 knowledge base.
- True human-in-the-loop pause via ``langgraph.types.interrupt()`` and
  resumption via ``langgraph.types.Command(resume=...)``.
- Persistent SQLite checkpointing (``storage/checkpoints.db``) so approvals
  survive CLI restarts.
- Duplicate-execution protection per ``thread_id``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.config.settings import LLMProvider, Settings, get_settings
from app.observability.tracing import LocalTracer, TraceRecord
from app.schemas.financial import Invoice, ReconciliationResult, Transaction
from app.tools.invoice_tools import load_validated_invoices
from app.tools.reconciliation_tools import load_validated_transactions, reconcile_records

logger = logging.getLogger(__name__)

ApprovalAction = Literal["approve", "reject", "escalate"]


class ReconciliationState(TypedDict, total=False):
    """Typed shared state flowing across every node in the LangGraph workflow."""

    thread_id: str
    reconciliation_id: str
    raw_bank_text: str | None
    use_llm_extraction: bool
    use_llm_narrative: bool
    use_rag_investigation: bool
    provider: str
    transactions: list[dict[str, Any]]
    invoices: list[dict[str, Any]]
    reconciliation: dict[str, Any]
    discrepancy_count: int
    investigations: list[dict[str, Any]]
    human_approval: dict[str, Any] | None
    report_path: str | None
    report_summary: str
    executed_nodes: list[str]
    workflow_status: str
    errors: list[str]


def _append_node(state: ReconciliationState, node_name: str) -> list[str]:
    return [*state.get("executed_nodes", []), node_name]


def _policy_lookup_for_item(
    status: str,
    notes: str,
    *,
    settings: Settings,
    use_rag: bool,
) -> dict[str, Any]:
    """Attach relevant accounting SOP guidance for a discrepancy item."""
    default_guidance = {
        "amount_mismatch": (
            "Check SOP-REC-002: short wire fees <= USD 100.00 may post to GL 6120 "
            "with a bank advice slip; discrepancies > USD 100.00 escalate to Finance Manager."
        ),
        "duplicate": (
            "Check POL-AP-001: flag duplicate payment immediately and obtain written "
            "bank/vendor confirmation before reversing or requesting a refund."
        ),
        "unmatched_transaction": (
            "Check POL-EXP-003: verify receipt and invoice reference with cardholder "
            "within 5 business days or flag for potential fraud review."
        ),
        "unmatched_invoice": (
            "Check POL-AP-001: confirm invoice approval status, PO/SOW reference "
            "(if > USD 1,000.00), and payment schedule (Net 30)."
        ),
    }

    guidance_entry: dict[str, Any] = {
        "status": status,
        "summary": notes,
        "policy_guidance": default_guidance.get(status, "Manual finance review required."),
        "sources": [],
    }

    if not use_rag:
        return guidance_entry

    try:
        from app.rag.retrieval import retrieve_documents

        category_map = {
            "amount_mismatch": "reconciliation",
            "duplicate": "accounts_payable",
            "unmatched_transaction": "expense_policy",
            "unmatched_invoice": "accounts_payable",
        }
        cat = category_map.get(status)
        metadata_filter = {"category": cat} if cat else None
        results = retrieve_documents(
            f"{status.replace('_', ' ')}: {notes}",
            top_k=1,
            metadata_filter=metadata_filter,
            settings=settings,
        )
        if results:
            doc, score = results[0]
            guidance_entry["policy_guidance"] = doc.page_content.strip()[:350]
            guidance_entry["sources"] = [
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page"),
                    "category": doc.metadata.get("category", "general"),
                    "distance": round(float(score), 4),
                }
            ]
    except Exception as exc:
        logger.warning("RAG lookup unavailable during investigation (%s); using SOP defaults.", exc)

    return guidance_entry


def build_reconciliation_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
    invoices_override: list[Invoice] | None = None,
    transactions_override: list[Transaction] | None = None,
) -> Any:
    """Build and compile the Phase 4 stateful LangGraph reconciliation workflow."""
    cfg = settings or get_settings()

    def extract_transactions(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: extract_transactions] thread=%s", state.get("thread_id"))
        raw_text = state.get("raw_bank_text")
        errors = list(state.get("errors", []))

        if transactions_override is not None:
            txns = transactions_override
        elif raw_text and state.get("use_llm_extraction", False):
            from app.agents.structured_extractor import extract_transactions_from_text

            provider: LLMProvider | None = state.get("provider")  # type: ignore[assignment]
            extracted = extract_transactions_from_text(
                raw_text, settings=cfg, provider_override=provider
            )
            txns = extracted.transactions
            if extracted.unparsed_notes:
                errors.extend(f"unparsed: {note}" for note in extracted.unparsed_notes)
        else:
            txns = load_validated_transactions(cfg.transactions_data_path)

        return {
            "transactions": [t.model_dump(mode="json") for t in txns],
            "errors": errors,
            "executed_nodes": _append_node(state, "extract_transactions"),
            "workflow_status": "transactions_extracted",
        }

    def retrieve_invoices(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: retrieve_invoices] thread=%s", state.get("thread_id"))
        invoices = (
            invoices_override
            if invoices_override is not None
            else load_validated_invoices(cfg.invoices_data_path)
        )
        return {
            "invoices": [i.model_dump(mode="json") for i in invoices],
            "executed_nodes": _append_node(state, "retrieve_invoices"),
            "workflow_status": "invoices_retrieved",
        }

    def match_transactions(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: match_transactions] thread=%s", state.get("thread_id"))
        invoices = [Invoice.model_validate(item) for item in state.get("invoices", [])]
        transactions = [Transaction.model_validate(item) for item in state.get("transactions", [])]
        rec_id = state.get("reconciliation_id") or f"REC-{uuid.uuid4().hex[:8].upper()}"

        result = reconcile_records(invoices, transactions, reconciliation_id=rec_id)
        return {
            "reconciliation_id": result.reconciliation_id,
            "reconciliation": result.model_dump(mode="json"),
            "discrepancy_count": result.discrepancy_count,
            "executed_nodes": _append_node(state, "match_transactions"),
            "workflow_status": "matched",
        }

    def route_after_match(
        state: ReconciliationState,
    ) -> Literal["investigate_discrepancies", "generate_report"]:
        if state.get("discrepancy_count", 0) > 0:
            return "investigate_discrepancies"
        return "generate_report"

    def investigate_discrepancies(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: investigate_discrepancies] thread=%s", state.get("thread_id"))
        rec = ReconciliationResult.model_validate(state["reconciliation"])
        use_rag = bool(state.get("use_rag_investigation", False))

        investigations: list[dict[str, Any]] = []
        for item in rec.items:
            if item.status == "matched":
                continue
            finding = _policy_lookup_for_item(
                item.status,
                item.notes,
                settings=cfg,
                use_rag=use_rag,
            )
            finding["invoice_id"] = item.invoice_id
            finding["transaction_id"] = item.transaction_id
            finding["difference"] = f"{item.difference:.2f}"
            investigations.append(finding)

        return {
            "investigations": investigations,
            "executed_nodes": _append_node(state, "investigate_discrepancies"),
            "workflow_status": "discrepancies_investigated",
        }

    def request_human_approval(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: request_human_approval] Pausing for human review.")
        rec = state["reconciliation"]
        payload = {
            "reconciliation_id": rec["reconciliation_id"],
            "discrepancy_count": rec["discrepancy_count"],
            "net_difference": rec["net_difference"],
            "currency": rec["currency"],
            "summary": rec["summary"],
            "findings": state.get("investigations", []),
            "instructions": (
                "Respond with {'action': 'approve'|'reject'|'escalate', "
                "'reviewer': '<name>', 'comment': '<optional note>'}."
            ),
        }
        # True LangGraph interrupt: persists state in SQLite until Command(resume=...).
        decision = interrupt(payload)

        if isinstance(decision, dict):
            action = str(decision.get("action", "escalate")).strip().lower()
            if action not in {"approve", "reject", "escalate"}:
                action = "escalate"
            approval_record = {
                "action": action,
                "reviewer": str(decision.get("reviewer", "operator")).strip() or "operator",
                "comment": str(decision.get("comment", "")).strip(),
                "decided_at": datetime.now(timezone.utc).isoformat(),
            }
        else:
            approval_record = {
                "action": "approve" if str(decision).strip().lower().startswith("y") else "escalate",
                "reviewer": "operator",
                "comment": str(decision),
                "decided_at": datetime.now(timezone.utc).isoformat(),
            }

        return {
            "human_approval": approval_record,
            "executed_nodes": _append_node(state, "request_human_approval"),
            "workflow_status": f"human_{approval_record['action']}",
        }

    def generate_report(state: ReconciliationState) -> dict[str, Any]:
        logger.info("[Node: generate_report] thread=%s", state.get("thread_id"))
        rec = ReconciliationResult.model_validate(state["reconciliation"])
        approval = state.get("human_approval")
        narrative_dict: dict[str, Any] | None = None

        if state.get("use_llm_narrative", False):
            try:
                from app.agents.structured_extractor import generate_reconciliation_narrative

                provider: LLMProvider | None = state.get("provider")  # type: ignore[assignment]
                narrative = generate_reconciliation_narrative(
                    rec, settings=cfg, provider_override=provider
                )
                narrative_dict = narrative.model_dump(mode="json")
            except Exception as exc:
                logger.warning("Skipping LLM narrative generation: %s", exc)

        approval_text = (
            f"Human decision: {approval['action']} by {approval['reviewer']}."
            if approval
            else "No human review required (exact match)."
        )
        full_summary = f"{rec.summary} {approval_text}"

        report_payload = {
            "thread_id": state.get("thread_id"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "reconciliation": rec.model_dump(mode="json"),
            "investigations": state.get("investigations", []),
            "human_approval": approval,
            "narrative": narrative_dict,
            "executed_nodes": _append_node(state, "generate_report"),
            "summary": full_summary,
        }

        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        report_file = cfg.reports_dir / f"{rec.reconciliation_id}.json"
        # Prevent overwriting an existing finalized report with duplicate execution.
        if not report_file.exists():
            report_file.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
            logger.info("Saved reconciliation report to %s", report_file)

        return {
            "report_path": str(report_file),
            "report_summary": full_summary,
            "executed_nodes": _append_node(state, "generate_report"),
            "workflow_status": "completed",
        }

    graph = StateGraph(ReconciliationState)
    graph.add_node("extract_transactions", extract_transactions)
    graph.add_node("retrieve_invoices", retrieve_invoices)
    graph.add_node("match_transactions", match_transactions)
    graph.add_node("investigate_discrepancies", investigate_discrepancies)
    graph.add_node("request_human_approval", request_human_approval)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "extract_transactions")
    graph.add_edge("extract_transactions", "retrieve_invoices")
    graph.add_edge("retrieve_invoices", "match_transactions")
    graph.add_conditional_edges(
        "match_transactions",
        route_after_match,
        {
            "investigate_discrepancies": "investigate_discrepancies",
            "generate_report": "generate_report",
        },
    )
    graph.add_edge("investigate_discrepancies", "request_human_approval")
    graph.add_edge("request_human_approval", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile(checkpointer=checkpointer)


@contextmanager
def open_sqlite_checkpointer(db_path: Path | None = None) -> Iterator[SqliteSaver]:
    """Open a persistent SQLite LangGraph checkpointer with safe cleanup."""
    target = db_path or get_settings().checkpoints_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def _extract_interrupt_payload(state_output: dict[str, Any]) -> dict[str, Any] | None:
    """Pull the interrupt request payload from a LangGraph invoke result."""
    interrupts = state_output.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def start_reconciliation_workflow(
    *,
    thread_id: str | None = None,
    raw_bank_text: str | None = None,
    use_llm_extraction: bool = False,
    use_llm_narrative: bool = False,
    use_rag_investigation: bool = False,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Start (or detect already-completed) persistent reconciliation workflow."""
    cfg = settings or get_settings()
    active_thread = thread_id or f"recon-{uuid.uuid4().hex[:8]}"
    active_provider = provider or cfg.llm_provider
    config = {"configurable": {"thread_id": active_thread}}
    started = time.perf_counter()

    with open_sqlite_checkpointer(cfg.checkpoints_db_path) as checkpointer:
        app_graph = build_reconciliation_graph(checkpointer=checkpointer, settings=cfg)

        existing = app_graph.get_state(config)
        if existing and existing.values and existing.values.get("workflow_status") == "completed":
            logger.info("Duplicate run prevented for completed thread_id=%s", active_thread)
            return {
                "thread_id": active_thread,
                "status": "already_completed",
                "values": existing.values,
                "interrupt": None,
            }
        if existing and existing.next:
            interrupt_payload = None
            for task in existing.tasks:
                if task.interrupts:
                    interrupt_payload = task.interrupts[0].value
                    break
            return {
                "thread_id": active_thread,
                "status": "awaiting_human_approval",
                "values": existing.values,
                "interrupt": interrupt_payload,
            }

        initial_state: ReconciliationState = {
            "thread_id": active_thread,
            "reconciliation_id": f"REC-{uuid.uuid4().hex[:8].upper()}",
            "raw_bank_text": raw_bank_text,
            "use_llm_extraction": use_llm_extraction,
            "use_llm_narrative": use_llm_narrative,
            "use_rag_investigation": use_rag_investigation,
            "provider": active_provider,
            "executed_nodes": [],
            "errors": [],
        }
        output = app_graph.invoke(initial_state, config=config)
        interrupt_payload = _extract_interrupt_payload(output)
        status = "awaiting_human_approval" if interrupt_payload else output.get("workflow_status", "completed")

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    LocalTracer(settings=cfg).record(
        TraceRecord(
            execution_id=active_thread,
            component="reconciliation_workflow",
            agent_input=f"start_reconciliation(thread_id={active_thread})",
            provider=active_provider,
            model_used=cfg.active_model_name(),
            tool_calls=[{"node": n} for n in output.get("executed_nodes", [])],
            tool_outputs=[status],
            duration_ms=duration_ms,
            errors=list(output.get("errors", [])),
            final_output=output.get("report_summary") or status,
        )
    )

    return {
        "thread_id": active_thread,
        "status": status,
        "values": output,
        "interrupt": interrupt_payload,
    }


def list_pending_approvals(*, settings: Settings | None = None) -> list[dict[str, Any]]:
    """Inspect SQLite checkpoints and list workflows paused for human approval."""
    cfg = settings or get_settings()
    if not cfg.checkpoints_db_path.exists():
        return []

    pending: list[dict[str, Any]] = []
    seen_threads: set[str] = set()

    with open_sqlite_checkpointer(cfg.checkpoints_db_path) as checkpointer:
        # Collect thread IDs first so SqliteSaver's cursor/lock is released
        # before calling get_state() on each thread.
        thread_ids: list[str] = []
        for checkpoint_tuple in checkpointer.list(None):
            thread_id = checkpoint_tuple.config.get("configurable", {}).get("thread_id")
            if thread_id and thread_id not in seen_threads:
                seen_threads.add(thread_id)
                thread_ids.append(thread_id)

        app_graph = build_reconciliation_graph(checkpointer=checkpointer, settings=cfg)
        for thread_id in thread_ids:
            snapshot = app_graph.get_state({"configurable": {"thread_id": thread_id}})
            if not snapshot or not snapshot.next:
                continue
            payload = None
            for task in snapshot.tasks:
                if task.interrupts:
                    payload = task.interrupts[0].value
                    break
            if payload is not None:
                pending.append(
                    {
                        "thread_id": thread_id,
                        "reconciliation_id": snapshot.values.get("reconciliation_id"),
                        "next_nodes": list(snapshot.next),
                        "interrupt": payload,
                    }
                )

    return pending


def resume_reconciliation_workflow(
    thread_id: str,
    *,
    action: ApprovalAction,
    reviewer: str = "operator",
    comment: str = "",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Resume a paused reconciliation workflow with a human approval decision."""
    cfg = settings or get_settings()
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()

    with open_sqlite_checkpointer(cfg.checkpoints_db_path) as checkpointer:
        app_graph = build_reconciliation_graph(checkpointer=checkpointer, settings=cfg)
        snapshot = app_graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise ValueError(f"No saved workflow found for thread_id '{thread_id}'.")
        if snapshot.values.get("workflow_status") == "completed":
            raise ValueError(f"Workflow '{thread_id}' is already completed (duplicate resume blocked).")
        if not snapshot.next:
            raise ValueError(f"Workflow '{thread_id}' is not paused for human approval.")

        output = app_graph.invoke(
            Command(resume={"action": action, "reviewer": reviewer, "comment": comment}),
            config=config,
        )

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    LocalTracer(settings=cfg).record(
        TraceRecord(
            execution_id=f"{thread_id}-resume",
            component="reconciliation_workflow",
            agent_input=f"resume(thread_id={thread_id}, action={action}, reviewer={reviewer})",
            provider=cfg.llm_provider,
            model_used=cfg.active_model_name(),
            tool_calls=[{"node": n} for n in output.get("executed_nodes", [])],
            tool_outputs=[output.get("workflow_status")],
            duration_ms=duration_ms,
            errors=list(output.get("errors", [])),
            final_output=output.get("report_summary", ""),
        )
    )

    return {
        "thread_id": thread_id,
        "status": output.get("workflow_status", "completed"),
        "values": output,
    }
