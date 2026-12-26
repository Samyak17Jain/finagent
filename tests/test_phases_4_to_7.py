"""Unit & integration tests for Phases 4–7 (LangGraph, Tracing, Eval, CLI)."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.cli import run_interactive_cli
from app.config.settings import Settings
from app.evaluation.evaluator import run_evaluation_suite
from app.observability.tracing import (
    LocalTracer,
    TraceRecord,
    configure_langsmith,
    redact_secrets,
)
from app.schemas.financial import Invoice, Transaction
from app.workflows.reconciliation_graph import (
    build_reconciliation_graph,
    list_pending_approvals,
    resume_reconciliation_workflow,
    start_reconciliation_workflow,
)


class TestPhase4LangGraphWorkflow:
    def test_exact_match_skips_investigation_and_human_approval(self, tmp_path: Path) -> None:
        inv = Invoice(
            invoice_id="INV-5001",
            vendor="CleanVendor LLC",
            category="SaaS",
            description="Exact match invoice",
            amount="100.00",
            status="pending",
            issue_date=date(2026, 12, 1),
            due_date=date(2026, 12, 31),
        )
        txn = Transaction(
            transaction_id="TXN-5001",
            date=date(2026, 12, 10),
            counterparty="CleanVendor LLC",
            description="Exact payment",
            amount="100.00",
            transaction_type="debit",
            reference_invoice_id="INV-5001",
        )
        cfg = Settings(_env_file=None, reports_dir=tmp_path / "reports")
        graph = build_reconciliation_graph(
            checkpointer=InMemorySaver(),
            settings=cfg,
            invoices_override=[inv],
            transactions_override=[txn],
        )
        out = graph.invoke(
            {
                "thread_id": "exact-1",
                "reconciliation_id": "REC-EXACT",
                "executed_nodes": [],
                "errors": [],
            },
            config={"configurable": {"thread_id": "exact-1"}},
        )
        assert "__interrupt__" not in out
        assert out["workflow_status"] == "completed"
        assert out["executed_nodes"] == [
            "extract_transactions",
            "retrieve_invoices",
            "match_transactions",
            "generate_report",
        ]
        assert Path(out["report_path"]).exists()

    def test_sqlite_checkpoint_interrupt_resume_and_duplicate_block(self, tmp_path: Path) -> None:
        cfg = Settings(
            _env_file=None,
            checkpoints_db_path=tmp_path / "checkpoints.db",
            reports_dir=tmp_path / "reports",
            traces_dir=tmp_path / "traces",
        )

        # Start workflow — should pause for human review on sample discrepancies
        started = start_reconciliation_workflow(thread_id="wf-hitl-1", settings=cfg)
        assert started["status"] == "awaiting_human_approval"
        assert started["interrupt"]["discrepancy_count"] > 0

        # Pending approvals should discover paused SQLite checkpoint
        pending = list_pending_approvals(settings=cfg)
        assert len(pending) == 1
        assert pending[0]["thread_id"] == "wf-hitl-1"

        # Restarting same thread returns awaiting_human_approval instead of duplicating
        dup_start = start_reconciliation_workflow(thread_id="wf-hitl-1", settings=cfg)
        assert dup_start["status"] == "awaiting_human_approval"

        # Resume with human approval
        resumed = resume_reconciliation_workflow(
            "wf-hitl-1",
            action="approve",
            reviewer="alice",
            comment="Confirmed wire fee and duplicate refund ticket.",
            settings=cfg,
        )
        assert resumed["status"] == "completed"
        assert resumed["values"]["human_approval"]["action"] == "approve"
        assert resumed["values"]["human_approval"]["reviewer"] == "alice"
        assert Path(resumed["values"]["report_path"]).exists()

        # Starting again after completion prevents duplicate execution
        already = start_reconciliation_workflow(thread_id="wf-hitl-1", settings=cfg)
        assert already["status"] == "already_completed"

        # Resuming again is blocked
        with pytest.raises(ValueError, match="already completed"):
            resume_reconciliation_workflow("wf-hitl-1", action="reject", settings=cfg)


class TestPhase5Observability:
    def test_redact_secrets_scrubs_keys_and_tokens(self) -> None:
        cfg = Settings(_env_file=None, groq_api_key="gsk_supersecretkey123456")
        sample = {
            "msg": "Failed auth with gsk_supersecretkey123456 and Bearer abcdefghijklmnop",
            "api_key": "should-hide",
            "nested": {"other": "lsv2_pt_abcdefghijklmnop123"},
        }
        cleaned = redact_secrets(sample, settings=cfg)
        serialized = json.dumps(cleaned)
        assert "gsk_supersecretkey123456" not in serialized
        assert "abcdefghijklmnop" not in serialized
        assert "lsv2_pt_" not in serialized
        assert cleaned["api_key"] == "[REDACTED]"

    def test_local_tracer_writes_and_reads_jsonl_safely(self, tmp_path: Path) -> None:
        cfg = Settings(_env_file=None, traces_dir=tmp_path / "traces", groq_api_key="gsk_secretvalue999999")
        tracer = LocalTracer(settings=cfg)
        tracer.record(
            TraceRecord(
                agent_input="Show pending invoices",
                provider="groq",
                model_used="openai/gpt-oss-120b",
                tool_calls=[{"name": "get_pending_invoices", "args": {}}],
                tool_outputs=['{"count": 4}'],
                duration_ms=42.5,
                final_output="Error leaking gsk_secretvalue999999",
            )
        )
        raw_file = tracer.trace_file.read_text(encoding="utf-8")
        assert "gsk_secretvalue999999" not in raw_file
        recent = tracer.read_recent(limit=5)
        assert len(recent) == 1
        assert recent[0].duration_ms == 42.5
        assert "[REDACTED]" in recent[0].final_output

    def test_configure_langsmith_stays_off_without_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key=None)
        enabled = configure_langsmith(cfg)
        assert enabled is False
        assert os.environ.get("LANGSMITH_TRACING") == "false"


class TestPhase6Evaluation:
    def test_evaluation_suite_passes_all_deterministic_checks(self, tmp_path: Path) -> None:
        cfg = Settings(
            _env_file=None,
            evals_dir=tmp_path / "evals",
            reports_dir=tmp_path / "reports",
        )
        summary = run_evaluation_suite(settings=cfg, include_rag=False, save_report=True)
        assert summary.total_cases == 11
        assert summary.passed_cases == 11
        assert summary.pass_rate == 100.0
        assert summary.saved_report_path is not None
        assert Path(summary.saved_report_path).exists()


class TestPhase7CLI:
    def test_interactive_cli_switches_provider_and_exits(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inputs = iter(["6", "0"])
        monkeypatch.setattr("builtins.input", lambda _: next(inputs))
        cfg = Settings(_env_file=None, llm_provider="groq")
        code = run_interactive_cli(initial_provider="groq", settings=cfg)
        out = capsys.readouterr().out
        assert code == 0
        assert "Switched active provider to: OLLAMA" in out
        assert "Active Provider: OLLAMA" in out
