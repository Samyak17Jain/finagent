"""Phase 1 financial operations agent built with LangChain 1.x ``create_agent``.

Supports switching between:
- Groq (free-tier cloud API via ``langchain-groq``)
- Ollama (local inference via ``langchain-ollama``)
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.config.settings import LLMProvider, Settings, get_settings
from app.observability.tracing import LocalTracer, TraceRecord
from app.tools.calculator_tools import calculate_total
from app.tools.invoice_tools import (
    get_all_invoices,
    get_invoice_by_id,
    get_pending_invoices,
)

logger = logging.getLogger(__name__)

FINANCIAL_SYSTEM_PROMPT = """You are FinAgent, a careful AI financial operations assistant.

You have access to read-only financial tools for querying fictional invoice records
and performing exact arithmetic.

Strict rules:
1. Always call the appropriate tool(s) to retrieve invoice data; never guess or invent invoices, amounts, dates, vendors, or statuses.
2. Whenever you need to sum two or more monetary amounts, ALWAYS call `calculate_total` instead of doing mental arithmetic.
3. `get_pending_invoices` returns ONLY invoices with status "pending". If a user asks about "unpaid", "outstanding", "overdue", "disputed", or "all" invoices, also call `get_all_invoices` and clearly distinguish each status.
4. When a user provides an invalid or non-existent invoice ID, call `get_invoice_by_id`, inspect the returned error, and clearly explain what happened.
5. Present monetary amounts cleanly with currency (e.g., USD 6,486.85) and reference exact invoice IDs.
6. If a request is outside your tools or unrelated to financial operations, politely explain what you can help with instead.
"""


def get_phase1_tools() -> list[BaseTool]:
    """Return the four Phase 1 tools registered with the agent."""
    return [
        get_pending_invoices,
        get_all_invoices,
        calculate_total,
        get_invoice_by_id,
    ]


def build_chat_model(
    settings: Settings | None = None,
    provider_override: LLMProvider | None = None,
) -> BaseChatModel:
    """Instantiate the configured chat model (Groq or Ollama).

    Args:
        settings: Optional settings override (useful in tests).
        provider_override: Optional provider override ("groq" or "ollama").

    Returns:
        A LangChain ``BaseChatModel`` instance supporting tool calling.
    """
    cfg = settings or get_settings()
    provider = provider_override or cfg.llm_provider

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = cfg.require_groq_api_key()
        logger.info("Initializing Groq chat model: %s", cfg.groq_model)
        return ChatGroq(
            model=cfg.groq_model,
            api_key=api_key,
            temperature=cfg.llm_temperature,
            max_retries=cfg.llm_max_retries,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        logger.info(
            "Initializing Ollama chat model: %s (base_url=%s)",
            cfg.ollama_model,
            cfg.ollama_base_url,
        )
        return ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=cfg.llm_temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Choose 'groq' or 'ollama'.")


def build_financial_agent(
    model: BaseChatModel | None = None,
    settings: Settings | None = None,
    provider_override: LLMProvider | None = None,
) -> Any:
    """Build the FinAgent LangChain 1.x tool-calling agent graph.

    Internally, ``langchain.agents.create_agent`` compiles a LangGraph
    ``CompiledStateGraph`` that alternates between calling the LLM and
    executing any requested tools until the model produces a final answer.
    """
    llm = model or build_chat_model(settings=settings, provider_override=provider_override)
    tools = get_phase1_tools()
    logger.info("Building FinAgent with %d tools: %s", len(tools), [t.name for t in tools])

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=FINANCIAL_SYSTEM_PROMPT,
    )


def _extract_tool_trace(messages: list[Any]) -> list[dict[str, Any]]:
    """Extract ordered tool call requests and outputs from agent messages."""
    calls_by_id: dict[str, dict[str, Any]] = {}
    ordered_calls: list[dict[str, Any]] = []

    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                entry = {
                    "id": tc.get("id", ""),
                    "name": tc.get("name", ""),
                    "args": tc.get("args", {}),
                    "output": None,
                }
                if entry["id"]:
                    calls_by_id[entry["id"]] = entry
                ordered_calls.append(entry)
        elif isinstance(msg, ToolMessage):
            entry = calls_by_id.get(msg.tool_call_id)
            if entry is not None:
                entry["output"] = msg.content

    return ordered_calls


def run_agent_query(
    agent: Any,
    query: str,
    *,
    provider: str | None = None,
    model_used: str | None = None,
    tracer: LocalTracer | None = None,
    enable_tracing: bool = True,
) -> dict[str, Any]:
    """Execute a natural-language query against the compiled FinAgent graph.

    Records a secret-safe local JSONL trace entry automatically when tracing is
    enabled.

    Returns:
        Dictionary containing ``execution_id``, ``answer``, ``tool_calls``, and
        ``error`` (if any).
    """
    cfg = get_settings()
    execution_id = uuid.uuid4().hex
    active_provider = provider or cfg.llm_provider
    active_model = model_used or cfg.active_model_name()
    started = time.perf_counter()

    if not query or not query.strip():
        return {
            "execution_id": execution_id,
            "answer": "Please enter a non-empty financial question.",
            "tool_calls": [],
            "error": "empty_query",
        }

    error_msg: str | None = None
    tool_calls: list[dict[str, Any]] = []
    final_content = ""

    try:
        result = agent.invoke({"messages": [{"role": "user", "content": query.strip()}]})
        messages = result.get("messages", [])
        if messages:
            last_msg = messages[-1]
            content = getattr(last_msg, "content", "")
            final_content = content if isinstance(content, str) else str(content)
        tool_calls = _extract_tool_trace(messages)
    except Exception as exc:
        logger.exception("Agent execution failed for query=%r", query)
        error_msg = f"{type(exc).__name__}: {exc}"
        final_content = (
            "An error occurred while running the agent. "
            f"Details: {error_msg}"
        )

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    if enable_tracing:
        active_tracer = tracer or LocalTracer(settings=cfg)
        try:
            active_tracer.record(
                TraceRecord(
                    execution_id=execution_id,
                    component="financial_agent",
                    agent_input=query.strip(),
                    provider=active_provider,
                    model_used=active_model,
                    tool_calls=[{"name": tc["name"], "args": tc["args"]} for tc in tool_calls],
                    tool_outputs=[tc["output"] for tc in tool_calls],
                    duration_ms=duration_ms,
                    errors=[error_msg] if error_msg else [],
                    final_output=final_content,
                )
            )
        except Exception as trace_exc:
            logger.warning("Failed to write local trace %s: %s", execution_id, trace_exc)

    return {
        "execution_id": execution_id,
        "answer": final_content,
        "tool_calls": tool_calls,
        "duration_ms": duration_ms,
        "error": error_msg,
    }
