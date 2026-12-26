"""Clean interactive terminal interface for FinAgent (Phase 7).

Allows users to:
1. Ask natural-language financial questions (showing tool calls & trace ID).
2. Query invoices directly (pending / all / by ID / exact total).
3. Search or ask the local accounting knowledge base (with metadata filter).
4. Start stateful LangGraph reconciliation workflows and inspect progress.
5. Review and approve/reject/escalate pending human-approval checkpoints.
6. Switch live between Groq and Ollama providers.
7. Run the deterministic evaluation suite or inspect recent local traces.
"""

from __future__ import annotations

from app.agents.financial_agent import build_financial_agent, run_agent_query
from app.config.settings import LLMProvider, Settings, get_settings
from app.evaluation.evaluator import run_evaluation_suite
from app.observability.tracing import LocalTracer
from app.rag.retrieval import answer_with_rag, retrieve_documents
from app.tools.calculator_tools import calculate_total
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
)
from app.workflows.reconciliation_graph import (
    ApprovalAction,
    list_pending_approvals,
    resume_reconciliation_workflow,
    start_reconciliation_workflow,
)


def _print_banner(provider: LLMProvider, settings: Settings) -> None:
    model = settings.groq_model if provider == "groq" else settings.ollama_model
    print("\n" + "=" * 72)
    print("  FinAgent — Interactive Financial Operations Console")
    print(f"  Active Provider: {provider.upper()} | Model: {model}")
    print("=" * 72)
    print("  1. Ask a financial question (LLM agent + tools)")
    print("  2. Query invoices (pending / all / by ID)")
    print("  3. Search or ask the accounting knowledge base (RAG)")
    print("  4. Start reconciliation workflow (LangGraph)")
    print("  5. Review pending human-approval requests")
    print("  6. Switch LLM provider (Groq <-> Ollama)")
    print("  7. Run evaluation suite")
    print("  8. View recent local traces")
    print("  0. Exit")
    print("=" * 72)


def _handle_ask_agent(provider: LLMProvider, settings: Settings) -> None:
    question = input("\nQuestion> ").strip()
    if not question:
        print("Empty question skipped.")
        return

    try:
        agent = build_financial_agent(settings=settings, provider_override=provider)
    except Exception as exc:
        print(f"Configuration/provider error: {exc}")
        return

    result = run_agent_query(
        agent,
        question,
        provider=provider,
        model_used=settings.groq_model if provider == "groq" else settings.ollama_model,
    )
    print("\n--- Tools Executed ---")
    if result["tool_calls"]:
        for idx, tc in enumerate(result["tool_calls"], start=1):
            print(f"  {idx}. {tc['name']}({tc['args']})")
    else:
        print("  (none)")
    print(f"--- FinAgent (trace={result['execution_id'][:10]}, {result.get('duration_ms', 0):.0f} ms) ---")
    print(result["answer"])


def _handle_invoice_menu() -> None:
    print("\n  a. Pending invoices + exact total")
    print("  b. All invoices summary")
    print("  c. Lookup invoice by ID")
    choice = input("Invoice option> ").strip().lower()

    if choice == "a":
        pending = get_pending_invoices.invoke({})
        amounts = [inv["amount"] for inv in pending["invoices"]]
        total = calculate_total.invoke({"amounts": amounts})
        print(f"\nPending invoices ({pending['count']}):")
        for inv in pending["invoices"]:
            print(f"  - {inv['invoice_id']} | {inv['vendor']} | {inv['currency']} {inv['amount']} | due {inv['due_date']}")
        print(f"Exact deterministic total: USD {total['total']}")
    elif choice == "b":
        data = get_all_invoices.invoke({})
        print(f"\nAll invoices ({data['count']}) | status_counts={data['status_counts']}")
        for inv in data["invoices"]:
            print(f"  - {inv['invoice_id']} [{inv['status']:<8}] | {inv['vendor']} | {inv['currency']} {inv['amount']}")
    elif choice == "c":
        inv_id = input("Invoice ID (e.g. INV-1002)> ").strip()
        res = get_invoice_by_id.invoke({"invoice_id": inv_id})
        if res.get("found"):
            inv = res["invoice"]
            print(f"\n{inv['invoice_id']} — {inv['vendor']} ({inv['status']})")
            print(f"  Amount: {inv['currency']} {inv['amount']} | Due: {inv['due_date']}")
            print(f"  Category: {inv['category']} | {inv['description']}")
        else:
            print(f"\nNot found: {res.get('error')}")
    else:
        print("Unknown invoice option.")


def _handle_rag_menu(provider: LLMProvider, settings: Settings) -> None:
    mode = input("\nMode: (s)earch only or (a)sk with LLM citations? [s/a]> ").strip().lower()
    query = input("Knowledge-base query> ").strip()
    if not query:
        print("Empty query skipped.")
        return
    category = input("Optional category filter (blank for none)> ").strip() or None
    metadata_filter = {"category": category.lower()} if category else None

    if mode == "a":
        try:
            ans = answer_with_rag(
                query,
                metadata_filter=metadata_filter,
                settings=settings,
                provider_override=provider,
            )
        except Exception as exc:
            print(f"RAG answer error: {exc}")
            return
        print(f"\nAnswer:\n{ans.answer}\n\nSources:")
        for src in ans.sources:
            print(f"  - {src.source}, p.{src.page} (category={src.category}, distance={src.score})")
    else:
        try:
            hits = retrieve_documents(query, metadata_filter=metadata_filter, settings=settings)
        except Exception as exc:
            print(f"RAG search error: {exc}")
            return
        print(f"\nFound {len(hits)} matching chunk(s):")
        for idx, (doc, score) in enumerate(hits, start=1):
            print(f"  {idx}. [{doc.metadata.get('source')}, p.{doc.metadata.get('page')}] (dist={score:.4f})")
            print(f"     {doc.page_content.replace(chr(10), ' ')[:200]}...")


def _handle_start_workflow(provider: LLMProvider, settings: Settings) -> None:
    custom_thread = input("\nThread ID (blank for auto-generated)> ").strip() or None
    use_rag = input("Use RAG policy lookup during investigation? [y/N]> ").strip().lower() == "y"
    use_narr = input("Generate LLM narrative in final report? [y/N]> ").strip().lower() == "y"

    res = start_reconciliation_workflow(
        thread_id=custom_thread,
        use_rag_investigation=use_rag,
        use_llm_narrative=use_narr,
        provider=provider,
        settings=settings,
    )
    print(f"\nWorkflow thread_id: {res['thread_id']}")
    print(f"Status:             {res['status']}")
    nodes = res.get("values", {}).get("executed_nodes", [])
    if nodes:
        print(f"Executed nodes:     {' -> '.join(nodes)}")
    if res["status"] == "awaiting_human_approval":
        print("\nPaused for human review! Use menu option 5 to approve/reject/escalate.")
        print(f"Summary: {res['interrupt'].get('summary')}")
    elif res.get("values", {}).get("report_path"):
        print(f"Report saved to:    {res['values']['report_path']}")


def _handle_pending_approvals(settings: Settings) -> None:
    pending = list_pending_approvals(settings=settings)
    if not pending:
        print("\nNo pending reconciliation approval requests.")
        return

    print(f"\nPending Approval Requests ({len(pending)}):")
    for idx, item in enumerate(pending, start=1):
        intr = item["interrupt"]
        print(
            f"  {idx}. thread_id={item['thread_id']} | rec={item['reconciliation_id']} "
            f"| discrepancies={intr.get('discrepancy_count')} | net_diff={intr.get('net_difference')}"
        )

    thread_id = input("\nEnter thread_id to review (blank to cancel)> ").strip()
    if not thread_id:
        return
    action_raw = input("Decision [approve/reject/escalate]> ").strip().lower()
    if action_raw not in {"approve", "reject", "escalate"}:
        print("Invalid decision; cancelled.")
        return
    reviewer = input("Reviewer name> ").strip() or "operator"
    comment = input("Optional comment> ").strip()

    action: ApprovalAction = action_raw  # type: ignore[assignment]
    try:
        res = resume_reconciliation_workflow(
            thread_id,
            action=action,
            reviewer=reviewer,
            comment=comment,
            settings=settings,
        )
    except Exception as exc:
        print(f"Resume error: {exc}")
        return

    print(f"\nResumed thread_id: {res['thread_id']} -> status={res['status']}")
    print(f"Report saved to:   {res['values'].get('report_path')}")
    print(f"Summary:           {res['values'].get('report_summary')}")


def _handle_evaluations(settings: Settings) -> None:
    include_rag = input("\nInclude local ChromaDB retrieval evals? [Y/n]> ").strip().lower() != "n"
    summary = run_evaluation_suite(settings=settings, include_rag=include_rag)
    print(f"\nEvaluation Result: {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate}%)")
    for cat, stats in summary.category_scores.items():
        print(f"  - {cat:<22}: {stats['passed']}/{stats['total']} ({stats['rate']}%)")
    if summary.saved_report_path:
        print(f"Saved report: {summary.saved_report_path}")


def _handle_recent_traces(settings: Settings) -> None:
    traces = LocalTracer(settings=settings).read_recent(limit=5)
    if not traces:
        print("\nNo local trace records yet.")
        return
    print(f"\nRecent Local Traces ({len(traces)}):")
    for t in traces:
        print(
            f"  - [{t.component}] id={t.execution_id[:10]} | {t.provider}/{t.model_used} "
            f"| {t.duration_ms:.0f} ms | tools={len(t.tool_calls)} | errors={len(t.errors)}"
        )
        print(f"    input: {t.agent_input[:90]}")


def run_interactive_cli(
    initial_provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> int:
    """Launch the interactive Phase 7 FinAgent terminal console."""
    cfg = settings or get_settings()
    provider: LLMProvider = initial_provider or cfg.llm_provider

    while True:
        _print_banner(provider, cfg)
        try:
            choice = input("Select> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting FinAgent.")
            return 0

        if choice == "0" or choice.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            return 0
        if choice == "1":
            _handle_ask_agent(provider, cfg)
        elif choice == "2":
            _handle_invoice_menu()
        elif choice == "3":
            _handle_rag_menu(provider, cfg)
        elif choice == "4":
            _handle_start_workflow(provider, cfg)
        elif choice == "5":
            _handle_pending_approvals(cfg)
        elif choice == "6":
            provider = "ollama" if provider == "groq" else "groq"
            print(f"\nSwitched active provider to: {provider.upper()}")
        elif choice == "7":
            _handle_evaluations(cfg)
        elif choice == "8":
            _handle_recent_traces(cfg)
        else:
            print("Invalid selection. Enter a number between 0 and 8.")
