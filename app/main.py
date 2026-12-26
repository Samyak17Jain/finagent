"""Phase 1 command-line runner for FinAgent.

Usage examples:
    python -m app.main --check-tools     # Verify all 4 tools locally (no API key needed)
    python -m app.main --demo            # Run sample queries through the live LLM agent
    python -m app.main --query "..."     # Ask a single question
    python -m app.main                   # Start interactive prompt
    python -m app.main --provider ollama # Temporarily switch provider
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Sequence

from app.agents.financial_agent import build_financial_agent, run_agent_query
from app.agents.structured_extractor import (
    extract_transactions_from_text,
    generate_reconciliation_narrative,
)
from app.cli import run_interactive_cli
from app.config.settings import LLMProvider, get_settings
from app.evaluation.evaluator import run_evaluation_suite
from app.observability.tracing import LocalTracer, configure_langsmith
from app.rag.retrieval import (
    answer_with_rag,
    index_knowledge_base,
    retrieve_documents,
)
from app.tools.calculator_tools import calculate_total
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
    load_validated_invoices,
)
from app.tools.reconciliation_tools import (
    load_validated_transactions,
    reconcile_records,
)
from app.workflows.reconciliation_graph import (
    ApprovalAction,
    list_pending_approvals,
    resume_reconciliation_workflow,
    start_reconciliation_workflow,
)

DEMO_QUERIES: tuple[str, ...] = (
    "What are all my pending invoices and what is their exact total?",
    "Give me a summary of all invoices grouped by status.",
    "Show me the details for invoice INV-1002.",
    "What is the status of invoice INV-9999?",
    "Calculate the exact total of 1250.50, 3400.75, 875.20, and 960.40.",
)


def _configure_logging(level: str) -> None:
    """Configure clean structured console logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _run_offline_tool_check() -> int:
    """Invoke all four Phase 1 tools directly without calling an LLM."""
    print("\n=== FinAgent Phase 1 — Offline Tool Verification ===\n")

    pending = get_pending_invoices.invoke({})
    print(f"1. get_pending_invoices() -> {pending['count']} pending invoices")
    pending_amounts = [inv["amount"] for inv in pending["invoices"]]

    total_result = calculate_total.invoke({"amounts": pending_amounts})
    print(f"2. calculate_total({pending_amounts}) -> USD {total_result['total']}")

    all_inv = get_all_invoices.invoke({})
    print(f"3. get_all_invoices() -> {all_inv['count']} total | status_counts={all_inv['status_counts']}")

    found = get_invoice_by_id.invoke({"invoice_id": "inv-1002"})
    missing = get_invoice_by_id.invoke({"invoice_id": "INV-9999"})
    invalid = get_invoice_by_id.invoke({"invoice_id": "bad id!"})
    print(f"4a. get_invoice_by_id('inv-1002') -> found={found['found']} ({found['invoice']['vendor']})")
    print(f"4b. get_invoice_by_id('INV-9999') -> found={missing['found']} | {missing['error']}")
    print(f"4c. get_invoice_by_id('bad id!')  -> found={invalid['found']} | {invalid['error']}")

    bad_calc = calculate_total.invoke({"amounts": ["10.00", "not-a-number"]})
    print(f"2b. calculate_total(invalid) -> {json.dumps(bad_calc)}")

    print("\nAll four tools executed cleanly.\n")
    return 0


def _print_result(query: str, result: dict) -> None:
    """Display an agent query, tool calls invoked, and final answer."""
    print("\n" + "=" * 72)
    print(f"USER: {query}")
    print("-" * 72)

    if result["tool_calls"]:
        print("TOOLS CALLED:")
        for idx, tc in enumerate(result["tool_calls"], start=1):
            print(f"  {idx}. {tc['name']}({tc['args']})")
    else:
        print("TOOLS CALLED: (none)")

    print("-" * 72)
    print(f"FINAGENT:\n{result['answer']}")
    print("=" * 72 + "\n")


def _run_offline_phase2_check() -> int:
    """Validate sample invoices/transactions via Pydantic and run reconciliation offline."""
    print("\n=== FinAgent Phase 2 — Offline Schema & Reconciliation Check ===\n")
    invoices = load_validated_invoices()
    transactions = load_validated_transactions()
    print(f"Validated {len(invoices)} Invoice records.")
    print(f"Validated {len(transactions)} Transaction records.\n")

    result = reconcile_records(invoices, transactions, reconciliation_id="REC-DEMO")
    print(result.summary)
    print(f"Requires human review: {result.requires_human_review}\n")

    print("Reconciliation Items:")
    for item in result.items:
        ref = item.invoice_id or item.transaction_id
        print(
            f"  - [{item.status:<21}] {ref:<8} | inv={item.invoice_amount:>8.2f} "
            f"| txn={item.transaction_amount:>8.2f} | diff={item.difference:>+9.2f}"
        )

    print("\nValidated ReconciliationResult JSON:")
    print(result.model_dump_json(indent=2))
    print()
    return 0


def _run_live_reconciliation(provider: LLMProvider) -> int:
    """Run deterministic reconciliation and add a validated LLM narrative summary."""
    settings = get_settings()
    invoices = load_validated_invoices()
    transactions = load_validated_transactions()
    result = reconcile_records(invoices, transactions)

    print("\n=== FinAgent Phase 2 — Deterministic Reconciliation + LLM Narrative ===\n")
    print(result.summary)
    print(f"Requires human review: {result.requires_human_review}\n")

    narrative = generate_reconciliation_narrative(
        result, settings=settings, provider_override=provider
    )
    print("EXECUTIVE SUMMARY:")
    print(f"  {narrative.executive_summary}\n")
    if narrative.risk_notes:
        print("RISK NOTES:")
        for note in narrative.risk_notes:
            print(f"  - {note}")
        print()
    if narrative.recommended_actions:
        print("RECOMMENDED ACTIONS:")
        for action in narrative.recommended_actions:
            print(f"  - {action}")
        print()
    return 0


def _run_transaction_extraction(raw_text: str, provider: LLMProvider) -> int:
    """Extract validated Transaction records from raw text via structured output."""
    settings = get_settings()
    extracted = extract_transactions_from_text(
        raw_text, settings=settings, provider_override=provider
    )
    print("\n=== FinAgent Phase 2 — Structured Transaction Extraction ===\n")
    print(extracted.model_dump_json(indent=2))
    print()
    return 0


def _run_rag_ingest(reset: bool) -> int:
    """Ingest PDF/TXT knowledge-base documents into persistent local ChromaDB."""
    settings = get_settings()
    print(f"\n=== FinAgent Phase 3 — RAG Ingestion ({settings.embedding_model}) ===\n")
    report = index_knowledge_base(settings=settings, reset=reset)
    print(f"Files found:     {report.files_found}")
    print(f"Files loaded:    {report.files_loaded}")
    print(f"Pages extracted: {report.pages_extracted}")
    print(f"Chunks indexed:  {report.chunks_created}")
    if report.files_skipped:
        print("Files skipped:")
        for name, reason in report.files_skipped:
            print(f"  - {name}: {reason}")
    print(f"\nChromaDB path:   {settings.chroma_persist_dir}\n")
    return 0


def _run_rag_search(query: str, category: str | None, top_k: int | None) -> int:
    """Run local similarity search against ChromaDB (no LLM call needed)."""
    settings = get_settings()
    metadata_filter = {"category": category.strip().lower()} if category else None
    results = retrieve_documents(
        query, top_k=top_k, metadata_filter=metadata_filter, settings=settings
    )
    print("\n=== FinAgent Phase 3 — RAG Similarity Search ===\n")
    print(f"Query:  {query}")
    print(f"Filter: {metadata_filter or '(none)'}\n")
    if not results:
        print("No matching documents found.\n")
        return 0

    for idx, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        cat = doc.metadata.get("category", "general")
        print(f"{idx}. [{src}, p.{page}] (category={cat}, distance={score:.4f})")
        preview = doc.page_content.replace("\n", " ").strip()
        print(f"   {preview[:260]}{'...' if len(preview) > 260 else ''}\n")
    return 0


def _run_rag_ask(
    question: str,
    category: str | None,
    top_k: int | None,
    provider: LLMProvider,
) -> int:
    """Answer a policy question using retrieved context + source citations."""
    settings = get_settings()
    metadata_filter = {"category": category.strip().lower()} if category else None
    rag_answer = answer_with_rag(
        question,
        top_k=top_k,
        metadata_filter=metadata_filter,
        settings=settings,
        provider_override=provider,
    )
    print("\n=== FinAgent Phase 3 — RAG Answer with Citations ===\n")
    print(f"QUESTION: {rag_answer.question}")
    if rag_answer.filter_used:
        print(f"FILTER:   {rag_answer.filter_used}")
    print("-" * 72)
    print(f"ANSWER:\n{rag_answer.answer}")
    print("-" * 72)
    print("SOURCES:")
    for src in rag_answer.sources:
        page_label = f", p.{src.page}" if src.page is not None else ""
        print(
            f"  - {src.source}{page_label} "
            f"(category={src.category}, doc_id={src.doc_id}, distance={src.score})"
        )
    print("=" * 72 + "\n")
    return 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FinAgent — AI Financial Operations Agent")
    parser.add_argument(
        "--check-tools",
        action="store_true",
        help="Run all four Phase 1 tools directly without calling an LLM.",
    )
    parser.add_argument(
        "--check-phase2",
        action="store_true",
        help="Validate Invoice/Transaction schemas and run deterministic reconciliation offline.",
    )
    parser.add_argument(
        "--reconcile",
        action="store_true",
        help="Run deterministic reconciliation and generate a structured LLM narrative.",
    )
    parser.add_argument(
        "--extract",
        type=str,
        default=None,
        help="Extract validated Transaction objects from raw bank memo text.",
    )
    parser.add_argument(
        "--ingest-rag",
        action="store_true",
        help="Load, chunk, embed (local sentence-transformers), and store KB docs in ChromaDB.",
    )
    parser.add_argument(
        "--reset-rag",
        action="store_true",
        help="Reset the ChromaDB collection before ingesting (use with --ingest-rag).",
    )
    parser.add_argument(
        "--search-rag",
        type=str,
        default=None,
        help="Run local similarity search against the indexed ChromaDB knowledge base.",
    )
    parser.add_argument(
        "--ask-rag",
        type=str,
        default=None,
        help="Answer a policy question using RAG context and source citations.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional metadata category filter for RAG queries.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve for RAG search/ask.",
    )
    parser.add_argument(
        "--workflow-start",
        action="store_true",
        help="Start the Phase 4 stateful LangGraph reconciliation workflow.",
    )
    parser.add_argument(
        "--workflow-pending",
        action="store_true",
        help="List reconciliation workflows paused for human approval.",
    )
    parser.add_argument(
        "--workflow-resume",
        type=str,
        default=None,
        help="Resume a paused workflow by thread_id.",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Custom thread_id for --workflow-start.",
    )
    parser.add_argument(
        "--decision",
        type=str,
        choices=["approve", "reject", "escalate"],
        default="approve",
        help="Human decision for --workflow-resume.",
    )
    parser.add_argument(
        "--reviewer",
        type=str,
        default="operator",
        help="Reviewer name for --workflow-resume.",
    )
    parser.add_argument(
        "--comment",
        type=str,
        default="",
        help="Optional approval comment for --workflow-resume.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the Phase 6 deterministic evaluation suite.",
    )
    parser.add_argument(
        "--no-rag-eval",
        action="store_true",
        help="Skip ChromaDB retrieval cases when running --evaluate.",
    )
    parser.add_argument(
        "--traces",
        type=int,
        nargs="?",
        const=10,
        default=None,
        help="Show the most recent local JSONL execution traces (default: 10).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a suite of demo queries exercising all four Phase 1 tools.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Execute a single natural-language financial query.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["groq", "ollama"],
        default=None,
        help="Override LLM_PROVIDER from .env for this run.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point for FinAgent."""
    args = _parse_args(argv)
    settings = get_settings()
    _configure_logging(settings.log_level)
    configure_langsmith(settings)

    if args.check_tools:
        return _run_offline_tool_check()

    if args.check_phase2:
        return _run_offline_phase2_check()

    if args.evaluate:
        summary = run_evaluation_suite(settings=settings, include_rag=not args.no_rag_eval)
        print("\n=== FinAgent Phase 6 — Evaluation Suite Results ===\n")
        print(f"Overall: {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate}%)")
        for cat, stats in summary.category_scores.items():
            print(f"  - {cat:<22}: {stats['passed']}/{stats['total']} ({stats['rate']}%)")
        print("\nCase Details:")
        for res in summary.results:
            mark = "PASS" if res.passed else "FAIL"
            print(f"  [{mark}] {res.case_id:<8} | {res.category:<22} | actual={res.actual}")
        if summary.saved_report_path:
            print(f"\nSaved report: {summary.saved_report_path}\n")
        return 0 if summary.passed_cases == summary.total_cases else 1

    if args.traces is not None:
        traces = LocalTracer(settings=settings).read_recent(limit=args.traces)
        print(f"\n=== FinAgent Local Traces (showing {len(traces)}) ===\n")
        for t in traces:
            print(
                f"  - [{t.component}] id={t.execution_id[:12]} | {t.provider}/{t.model_used} "
                f"| {t.duration_ms:.0f} ms | tools={len(t.tool_calls)} | errors={len(t.errors)}"
            )
            print(f"    input: {t.agent_input}")
        print()
        return 0

    if args.workflow_pending:
        pending = list_pending_approvals(settings=settings)
        print(f"\n=== Pending Reconciliation Approvals ({len(pending)}) ===\n")
        for item in pending:
            intr = item["interrupt"]
            print(
                f"  - thread_id={item['thread_id']} | rec={item['reconciliation_id']} "
                f"| discrepancies={intr.get('discrepancy_count')} | net_diff={intr.get('net_difference')}"
            )
        print()
        return 0

    if args.workflow_start:
        res = start_reconciliation_workflow(
            thread_id=args.thread_id,
            provider=args.provider or settings.llm_provider,
            settings=settings,
        )
        print("\n=== FinAgent Phase 4 — Reconciliation Workflow ===\n")
        print(f"thread_id: {res['thread_id']}")
        print(f"status:    {res['status']}")
        print(f"nodes:     {' -> '.join(res.get('values', {}).get('executed_nodes', []))}")
        if res["status"] == "awaiting_human_approval":
            print(f"summary:   {res['interrupt'].get('summary')}")
            print(
                f"\nResume with:\n  python -m app.main --workflow-resume {res['thread_id']} "
                "--decision approve --reviewer your_name\n"
            )
        elif res.get("values", {}).get("report_path"):
            print(f"report:    {res['values']['report_path']}\n")
        return 0

    if args.workflow_resume is not None:
        action: ApprovalAction = args.decision  # type: ignore[assignment]
        try:
            res = resume_reconciliation_workflow(
                args.workflow_resume,
                action=action,
                reviewer=args.reviewer,
                comment=args.comment,
                settings=settings,
            )
        except Exception as exc:
            print(f"\nWorkflow resume error: {exc}\n", file=sys.stderr)
            return 1
        print("\n=== FinAgent Phase 4 — Workflow Resumed ===\n")
        print(f"thread_id: {res['thread_id']}")
        print(f"status:    {res['status']}")
        print(f"report:    {res['values'].get('report_path')}")
        print(f"summary:   {res['values'].get('report_summary')}\n")
        return 0

    if args.ingest_rag:
        try:
            return _run_rag_ingest(reset=args.reset_rag)
        except Exception as exc:
            print(f"\nRAG ingestion error: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            return 1

    if args.search_rag is not None:
        try:
            return _run_rag_search(args.search_rag, category=args.category, top_k=args.top_k)
        except Exception as exc:
            print(f"\nRAG search error: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            return 1

    provider: LLMProvider = args.provider or settings.llm_provider
    model_name = settings.groq_model if provider == "groq" else settings.ollama_model
    print(f"Starting FinAgent (provider={provider}, model={model_name})")

    if args.ask_rag is not None:
        try:
            return _run_rag_ask(
                args.ask_rag,
                category=args.category,
                top_k=args.top_k,
                provider=provider,
            )
        except Exception as exc:
            print(f"\nRAG answer error: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            return 1

    if args.reconcile:
        try:
            return _run_live_reconciliation(provider)
        except Exception as exc:
            print(f"\nReconciliation error: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            return 1

    if args.extract is not None:
        try:
            return _run_transaction_extraction(args.extract, provider)
        except Exception as exc:
            print(f"\nExtraction error: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            return 1

    if not args.demo and args.query is None:
        return run_interactive_cli(initial_provider=provider, settings=settings)

    try:
        agent = build_financial_agent(settings=settings, provider_override=provider)
    except ValueError as exc:
        print(f"\nConfiguration error: {exc}\n", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\nFailed to initialize agent: {type(exc).__name__}: {exc}\n", file=sys.stderr)
        return 1

    if args.demo:
        for query in DEMO_QUERIES:
            _print_result(query, run_agent_query(agent, query, provider=provider, model_used=model_name))
        return 0

    result = run_agent_query(agent, args.query, provider=provider, model_used=model_name)
    _print_result(args.query, result)
    return 0 if result["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
