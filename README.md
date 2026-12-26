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
│   ├── main.py                      # CLI entry point (offline checks, demo, REPL)
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py              # Pydantic Settings & provider switching
│   ├── agents/
│   │   ├── __init__.py
│   │   └── financial_agent.py       # LangChain 1.x agent factory & runner
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── invoice_tools.py         # Read-only invoice lookup tools
│   │   └── calculator_tools.py      # Deterministic Decimal arithmetic tool
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingestion.py             # (Phase 3) PDF/TXT loading & chunking
│   │   ├── embeddings.py            # (Phase 3) Local sentence-transformers wrapper
│   │   └── retrieval.py             # (Phase 3) ChromaDB retrieval & citations
│   ├── workflows/
│   │   ├── __init__.py
│   │   └── reconciliation_graph.py  # (Phase 4) Stateful LangGraph workflow
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py             # (Phase 6) Deterministic eval suite
│   ├── observability/
│   │   ├── __init__.py
│   │   └── tracing.py               # (Phase 5) Local tracer + optional LangSmith
│   └── data/
│       ├── sample_invoices.json     # Fictional invoice dataset
│       └── knowledge_base/          # (Phase 3) Sample accounting policy docs
├── tests/
│   └── test_phase1_tools.py         # Unit tests for Phase 1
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
| **Phase 1** | Basic LangChain 1.x tool-calling agent (`get_pending_invoices`, `get_all_invoices`, `calculate_total`, `get_invoice_by_id`), Groq + Ollama provider switch, `Decimal` math, unit tests | ✅ Complete (offline checks & 19/19 tests passing) |
| **Phase 2** | Pydantic structured outputs: `Invoice`, `Transaction`, `ReconciliationResult` with strict validation & deterministic math | ⏳ Planned |
| **Phase 3** | Complete local RAG pipeline: PDF/TXT ingestion, configurable chunking, local `sentence-transformers` embeddings, ChromaDB storage, metadata filtering, source-cited answers, sample accounting docs | ⏳ Planned |
| **Phase 4** | Stateful LangGraph reconciliation workflow (`extract_transactions` → `retrieve_invoices` → `match_transactions` → `investigate_discrepancies` → `request_human_approval` → `generate_report`), conditional routing, persistent checkpointing, human-in-the-loop interrupts & resumption | ⏳ Planned |
| **Phase 5** | Optional LangSmith integration + local JSON tracing (execution ID, input, model, tool calls/outputs, duration, errors, final output; secrets never logged) | ⏳ Planned |
| **Phase 6** | Deterministic evaluation framework (test questions, expected answers, tool-selection correctness, calculation accuracy, retrieval relevance, task completion rate) | ⏳ Planned |
| **Phase 7** | Full interactive CLI interface (Q&A, invoices, knowledge base search, reconciliation runs, pending approvals, live provider switching) | ⏳ Planned |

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

## Quick Start (Current: Phase 1)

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

# Interactive mode
.\venv\Scripts\python.exe -m app.main
```

### Phase 1 Tools

| Tool | Description |
|------|-------------|
| `get_pending_invoices()` | Returns invoices strictly with status `pending` (excludes `overdue` and `disputed`) |
| `get_all_invoices()` | Returns all invoices with summary counts grouped by status |
| `calculate_total(amounts)` | Exact `Decimal` summation with `ROUND_HALF_UP` and strict input validation |
| `get_invoice_by_id(invoice_id)` | Case-insensitive lookup with regex format validation and clear not-found errors |

---

## Security & Cost Notes

- Never commit `.env` or share API keys in logs, issues, or commits.
- Runtime databases, vector stores, checkpoints, and trace files under `storage/` are excluded via `.gitignore`.
- Groq's free-tier rate limits and active model lineup can change over time; check <https://console.groq.com/docs/models> and adjust `GROQ_MODEL` in `.env` if needed.

---

## License

Educational / portfolio project. Add a license (e.g., MIT) before redistributing if desired.
