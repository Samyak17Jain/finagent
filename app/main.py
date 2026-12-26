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
from app.config.settings import LLMProvider, get_settings
from app.tools.calculator_tools import calculate_total
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FinAgent — Phase 1 Tool-Calling Agent")
    parser.add_argument(
        "--check-tools",
        action="store_true",
        help="Run all four Phase 1 tools directly without calling an LLM.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a suite of demo queries exercising all four tools.",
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
    """Main CLI entry point for Phase 1."""
    args = _parse_args(argv)
    settings = get_settings()
    _configure_logging(settings.log_level)

    if args.check_tools:
        return _run_offline_tool_check()

    provider: LLMProvider = args.provider or settings.llm_provider
    model_name = settings.groq_model if provider == "groq" else settings.ollama_model
    print(f"Starting FinAgent (provider={provider}, model={model_name})")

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
            _print_result(query, run_agent_query(agent, query))
        return 0

    if args.query is not None:
        result = run_agent_query(agent, args.query)
        _print_result(args.query, result)
        return 0 if result["error"] is None else 1

    print("Interactive mode — type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting FinAgent.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            return 0

        _print_result(user_input, run_agent_query(agent, user_input))


if __name__ == "__main__":
    raise SystemExit(main())
