"""Read-only RAG retrieval tool exposing the local accounting knowledge base."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import tool

from app.rag.retrieval import retrieve_documents

logger = logging.getLogger(__name__)


@tool
def search_knowledge_base(query: str, category: str | None = None) -> dict[str, Any]:
    """Search FinAgent's accounting policies, SOPs, and close checklists.

    Args:
        query: Natural-language policy question (e.g., "approval threshold above 2500").
        category: Optional metadata filter such as ``accounts_payable``,
            ``reconciliation``, ``expense_policy``, or ``month_end_close``.

    Returns:
        Dictionary containing matching excerpts with source filenames, pages,
        categories, and distance scores.
    """
    logger.info("Tool invoked: search_knowledge_base(query=%r, category=%r)", query, category)
    metadata_filter = {"category": category.strip().lower()} if category and category.strip() else None

    try:
        results = retrieve_documents(query, metadata_filter=metadata_filter)
    except Exception as exc:
        logger.error("Knowledge-base search failed: %s", exc)
        return {"error": f"Knowledge-base search failed: {exc}", "results": []}

    formatted = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "category": doc.metadata.get("category", "general"),
            "doc_id": doc.metadata.get("doc_id"),
            "score": round(float(score), 4),
            "content": doc.page_content,
        }
        for doc, score in results
    ]
    return {
        "count": len(formatted),
        "filter_used": metadata_filter,
        "results": formatted,
    }
