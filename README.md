# FinAgent — AI Financial Operations Agent

**FinAgent** is a modular, production-minded, **100% free-to-run** AI financial operations assistant built with **LangChain 1.x**, **LangGraph**, **Groq** (free tier), **Ollama** (local), **sentence-transformers**, and **ChromaDB**.

It is designed as a serious AI engineering portfolio and learning project demonstrating end-to-end mastery of modern agentic AI patterns — without relying on paid APIs or monolithic scripts.

> **Disclaimer:** All financial records, invoices, transactions, and accounting documents in this repository are **100% fictional**. Tool execution is strictly read-only for data retrieval, sensitive actions require human approval, and all monetary arithmetic uses deterministic Python `Decimal` precision rather than LLM-generated math.

---

## Key Capabilities & Scope

FinAgent covers the full stack of modern AI engineering concepts across **7 incremental phases**:

- **LLM Tool Calling & Agent Loop** — LangChain 1.x `create_agent` backed by LangGraph's `CompiledStateGraph`
- **Structured Outputs** — Pydantic validation for `Invoice`, `Transaction`, and `ReconciliationResult`
- **Local RAG Pipeline** — Document ingestion (PDF & TXT), chunking, local embeddings (`BAAI/bge-small-en-v1.5`), ChromaDB vector storage (adaptable to PostgreSQL + `pgvector`), metadata filtering, and source-cited answers
- **Stateful Workflows & Human-in-the-Loop** — Multi-node LangGraph `StateGraph` with conditional routing, persistent checkpointing, interrupts for human approval, and workflow resumption
- **Observability & Tracing** — Optional LangSmith integration + always-available local JSON tracing (execution ID, inputs, model, tool calls/outputs, latency, errors — zero secret leakage)
- **Deterministic Evaluation** — Automated test suite measuring tool-selection accuracy, arithmetic precision, retrieval relevance, and task completion rate
- **Interactive CLI** — Terminal interface for Q&A, invoice lookup, knowledge-base search, reconciliation runs, approval reviews, and live provider switching (Groq ↔ Ollama)

---

## Architecture Overview

```mermaid
flowchart TD
    User["User / Interactive CLI"] --> Agent["Financial Agent<br/>(LangChain 1.x create_agent)"]
    User --> Recon["Reconciliation Workflow<br/>(LangGraph StateGraph)"]

    Agent --> LLM["LLM Provider Switch<br/>Groq Free Tier | Ollama Local"]
    Agent --> Tools["Deterministic Read-Only Tools<br/>Invoice Queries & Decimal Calculator"]
    Agent --> RAG["Local RAG Pipeline<br/>sentence-transformers + ChromaDB"]

    Recon --> N1["extract_transactions"]
    N1 --> N2["retrieve_invoices"]
    N2 --> N3["match_transactions"]
    N3 -->|Discrepancies found| N4["investigate_discrepancies"]
    N4 --> N5["request_human_approval<br/>(Interrupt & Resume)"]
    N5 --> N6["generate_report"]
    N3 -->|Exact match| N6

    Agent --> Obs["Observability<br/>Local Tracing + Optional LangSmith"]
    Recon --> Obs
    Eval["Evaluation Framework"] --> Agent
    Eval --> RAG
```

---

## Zero-Cost Tech Stack

Every core component runs **free of charge** with no credit card or paid subscription required:

| Layer | Choice | Notes |
|-------|--------|-------|
| **Primary LLM** | **Groq API** (free tier) | Default: `openai/gpt-oss-120b` *(open-weight model hosted on Groq, NOT paid OpenAI API)*; configurable via `GROQ_MODEL` |
| **Secondary LLM** | **Ollama** (local) | Default: `qwen3:8b` (native tool calling); switch via `LLM_PROVIDER=ollama` |
| **Embeddings** | **sentence-transformers** (local) | e.g., `BAAI/bge-small-en-v1.5` — no paid embedding API |
| **Vector Database** | **ChromaDB** (local) | Persistent local storage; architecture kept adaptable to PostgreSQL + `pgvector` |
| **Agent Framework** | **LangChain 1.x** | Current `langchain.agents.create_agent` API |
| **Orchestration & State** | **LangGraph** | `StateGraph`, `TypedDict`, conditional edges, checkpointing, interrupts |
| **Validation & Config** | **Pydantic v2** & `pydantic-settings` | Strict data schemas, `SecretStr` protection, env-var validation |
| **Tracing (Optional)** | **LangSmith** + Local Tracer | LangSmith is strictly optional (`LANGSMITH_TRACING=false` by default) |
| **Testing** | **pytest** | Unit tests for tools, schemas, config, calculations, and evaluation logic |

---

## Project Structure

```text
finagent/
├── app/
│   ├── __init__.py
│   ├── cli.py                       # Interactive terminal console
│   ├── main.py                      # Unified CLI entry point (flags + REPL)
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py              # Pydantic Settings & provider switching
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── financial_agent.py       # LangChain 1.x agent factory & runner
│   │   └── structured_extractor.py  # LLM structured output helpers
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── financial.py             # Pydantic Invoice, Transaction & ReconciliationResult
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── invoice_tools.py         # Read-only validated invoice lookup tools
│   │   ├── calculator_tools.py      # Deterministic Decimal arithmetic tool
│   │   ├── reconciliation_tools.py  # Deterministic reconciliation engine
│   │   └── rag_tools.py             # Knowledge-base search tool
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingestion.py             # PDF/TXT loading, metadata & chunking
│   │   ├── embeddings.py            # Local BAAI/bge-small-en-v1.5 wrapper
│   │   └── retrieval.py             # ChromaDB retrieval & citations
│   ├── workflows/
│   │   ├── __init__.py
│   │   └── reconciliation_graph.py  # Stateful LangGraph workflow
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py             # Deterministic eval suite
│   ├── observability/
│   │   ├── __init__.py
│   │   └── tracing.py               # Local tracer + optional LangSmith
│   └── data/
│       ├── sample_invoices.json     # Fictional invoice dataset
│       ├── sample_transactions.json # Fictional bank transaction dataset
│       └── knowledge_base/          # Sample accounting policies (TXT & PDF)
├── tests/
│   ├── test_phase1_tools.py         # Phase 1 tools & agent helper tests
│   ├── test_phase2_schemas.py       # Phase 2 Pydantic schemas & reconciliation tests
│   ├── test_phase3_rag.py           # Phase 3 RAG ingestion & ChromaDB tests
│   └── test_phases_4_to_7.py        # Phases 4–7 LangGraph, tracing, eval & CLI tests
├── storage/                         # Git-ignored runtime DBs, checkpoints & logs
├── .env.example                     # Safe environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Implementation Roadmap

| Phase | Scope | Status |
|-------|-------|--------|
| **Phase 1** | Basic LangChain 1.x tool-calling agent (`get_pending_invoices`, `get_all_invoices`, `calculate_total`, `get_invoice_by_id`), Groq + Ollama provider switch, `Decimal` math, unit tests | ✅ Verified |
| **Phase 2** | Pydantic structured outputs: `Invoice`, `Transaction`, `ReconciliationResult`, `ReconciliationNarrative`, deterministic reconciliation engine, `with_structured_output()` extraction | ✅ Complete (offline checks & verified) |
| **Phase 3** | Complete local RAG pipeline: PDF/TXT ingestion, configurable chunking, local `BAAI/bge-small-en-v1.5` embeddings, persistent ChromaDB (`pgvector`-ready), metadata filtering, source-cited answers, sample accounting docs | ✅ Complete (indexed & verified) |
| **Phase 4** | Stateful LangGraph reconciliation workflow (`extract_transactions` → `retrieve_invoices` → `match_transactions` → `investigate_discrepancies` → `request_human_approval` → `generate_report`), conditional routing, persistent SQLite checkpointing, `interrupt()` / `Command(resume=...)` | ✅ Complete (verified end-to-end) |
| **Phase 5** | Optional LangSmith integration + local secret-redacting JSONL tracer (execution ID, input, model, tool calls/outputs, duration, errors, final output) | ✅ Complete (verified) |
| **Phase 6** | Deterministic evaluation framework (`tool_selection`, `calculation_accuracy`, `retrieval_relevance`, `task_completion`) with saved JSON reports | ✅ Complete (15/15 — 100%) |
| **Phase 7** | Full interactive CLI interface (Q&A, invoices, knowledge base search/ask, reconciliation runs, pending approvals, live provider switching, evals, traces) | ✅ Complete (48/48 tests passing) |

---

## Engineering Standards

1. **Modular architecture** — clear separation of config, agents, tools, RAG, workflows, observability, and evaluation.
2. **Type hints & docstrings** throughout critical modules.
3. **Pydantic validation** for configuration and structured outputs.
4. **No hardcoded secrets** — API keys live only in local `.env` (git-ignored) and are wrapped in `SecretStr`.
5. **Deterministic financial math** — all monetary calculations use Python `decimal.Decimal` with `ROUND_HALF_UP`.
6. **Safety by design** — read-only data tools, strict input validation (e.g., rejecting malformed invoice IDs and boolean coercion), no unrestricted DB execution, duplicate-action prevention, and human approval gates for sensitive operations.
7. **Structured logging & graceful error handling** for invalid queries, missing records, and API failures.
8. **Current library APIs** — uses LangChain 1.x `create_agent` rather than deprecated `AgentExecutor` tutorials.

---

## Quick Start

### Prerequisites
- Python 3.11+
- Either a free **Groq API key** from <https://console.groq.com/keys> **or** **Ollama** installed locally (<https://ollama.com>)

### Setup (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment (if not already created)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
.\venv\Scripts\pip.exe install -r requirements.txt

# 3. Create your local environment file
Copy-Item .env.example .env
```

Edit `.env` and configure your provider:
- **Groq (default):** paste your key into `GROQ_API_KEY=...`
- **Ollama (local):** set `LLM_PROVIDER=ollama` and pull a tool-calling model:
  ```powershell
  ollama pull qwen3:8b
  ```

### Run & Verify

```powershell
# Verify all 4 tools offline (no API key required)
.\venv\Scripts\python.exe -m app.main --check-tools

# Run unit tests
.\venv\Scripts\pytest.exe -v

# Run all 5 demo queries through the live LLM agent
.\venv\Scripts\python.exe -m app.main --demo

# Ask a single question
.\venv\Scripts\python.exe -m app.main --query "What are my pending invoices and their exact total?"

# Temporarily switch provider for one run
.\venv\Scripts\python.exe -m app.main --provider ollama --query "Show details for INV-1002"

# Verify Phase 2 schemas & deterministic reconciliation offline
.\venv\Scripts\python.exe -m app.main --check-phase2

# Run live Phase 2 structured extraction from raw bank memo text
.\venv\Scripts\python.exe -m app.main --extract "Paid BrightPath Legal LLP $875.20 on 2026-12-24 for INV-1003 via wire (ref TXN-9001)."

# Run live Phase 2 reconciliation with validated LLM executive narrative
.\venv\Scripts\python.exe -m app.main --reconcile

# Index sample accounting docs (PDF & TXT) into local ChromaDB
.\venv\Scripts\python.exe -m app.main --ingest-rag --reset-rag

# Search knowledge base locally (with optional metadata category filter)
.\venv\Scripts\python.exe -m app.main --search-rag "Who approves invoices above 2500?"
.\venv\Scripts\python.exe -m app.main --search-rag "wire fee GL account" --category reconciliation

# Ask a policy question with source citations (uses configured LLM)
.\venv\Scripts\python.exe -m app.main --ask-rag "What happens if a wire settlement is short by USD 50?"

# Start persistent LangGraph reconciliation workflow (pauses on discrepancies)
.\venv\Scripts\python.exe -m app.main --workflow-start --thread-id demo-01

# Review workflows paused for human approval
.\venv\Scripts\python.exe -m app.main --workflow-pending

# Approve/reject/escalate and resume the checkpointed workflow
.\venv\Scripts\python.exe -m app.main --workflow-resume demo-01 --decision approve --reviewer your_name

# Run the deterministic evaluation suite (includes local ChromaDB retrieval)
.\venv\Scripts\python.exe -m app.main --evaluate

# View recent secret-safe local JSONL execution traces
.\venv\Scripts\python.exe -m app.main --traces 10

# Launch the full interactive console (Phase 7)
.\venv\Scripts\python.exe -m app.main
```

### Available Tools

| Tool | Description |
|------|-------------|
| `get_pending_invoices()` | Returns invoices strictly with status `pending` (excludes `overdue` and `disputed`) |
| `get_all_invoices()` | Returns all invoices with summary counts grouped by status |
| `calculate_total(amounts)` | Exact `Decimal` summation with `ROUND_HALF_UP` and strict input validation |
| `get_invoice_by_id(invoice_id)` | Case-insensitive lookup with regex format validation and clear not-found errors |
| `reconcile_invoices_and_transactions()` | Deterministic invoice-to-transaction matching returning validated `ReconciliationResult` |
| `search_knowledge_base(query, category)` | Similarity search over indexed accounting policy documents with optional metadata filtering |

---

## Security & Cost Notes

- Never commit `.env` or share API keys in logs, issues, or commits.
- Runtime databases, vector stores, checkpoints, and trace files under `storage/` are excluded via `.gitignore`.
- Groq's free-tier rate limits and active model lineup can change over time; check <https://console.groq.com/docs/models> and adjust `GROQ_MODEL` in `.env` if needed.

---

## License

Educational / portfolio project. Add a license (e.g., MIT) before redistributing if desired.
