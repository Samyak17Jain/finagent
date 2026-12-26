"""Vector store management, similarity retrieval, and source-cited RAG answers.

Uses persistent **ChromaDB** by default, encapsulated behind ``get_vector_store()``
so migrating to PostgreSQL + ``pgvector`` later only requires adding a backend
adapter here without changing retrieval or agent code.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, Field

from app.agents.financial_agent import build_chat_model
from app.config.settings import LLMProvider, Settings, get_settings
from app.rag.embeddings import get_embedding_model
from app.rag.ingestion import IngestionReport, ingest_directory

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """You are FinAgent, a careful AI financial operations assistant.

Answer the user's question using ONLY the provided context excerpts from the
accounting knowledge base.

Strict rules:
1. If the context does not contain enough information to answer, clearly state
   that the knowledge base does not cover it — do NOT guess or fabricate policies.
2. Cite the exact source filename(s) and page number(s) inline in brackets, e.g.
   [ap_invoice_policy.txt, p.1] or [month_end_close_checklist.pdf, p.1].
3. Preserve exact dollar thresholds, document IDs, GL codes, and timelines verbatim.
"""


class SourceReference(BaseModel):
    """Citation metadata for a retrieved knowledge-base chunk."""

    source: str
    page: int | None = None
    category: str = "general"
    doc_id: str | None = None
    score: float | None = Field(default=None, description="Vector distance score (lower is closer).")
    excerpt: str = Field(description="Short preview snippet of the cited chunk.")


class RAGAnswer(BaseModel):
    """Answer returned by the RAG pipeline alongside explicit source citations."""

    question: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    filter_used: dict[str, Any] | None = None


def get_vector_store(
    *,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
) -> VectorStore:
    """Return the configured vector store (ChromaDB locally; pgvector-ready)."""
    cfg = settings or get_settings()
    embedder = embeddings or get_embedding_model(cfg.embedding_model)

    if cfg.vector_store_backend == "chroma":
        from langchain_chroma import Chroma

        target_dir = persist_dir or cfg.chroma_persist_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        name = collection_name or cfg.chroma_collection_name
        logger.info("Opening ChromaDB collection '%s' at %s", name, target_dir)
        return Chroma(
            collection_name=name,
            embedding_function=embedder,
            persist_directory=str(target_dir),
        )

    if cfg.vector_store_backend == "pgvector":
        raise NotImplementedError(
            "PostgreSQL + pgvector backend is reserved for future deployment. "
            "Set VECTOR_STORE_BACKEND=chroma for local execution."
        )

    raise ValueError(f"Unsupported VECTOR_STORE_BACKEND: {cfg.vector_store_backend!r}")


def index_knowledge_base(
    *,
    settings: Settings | None = None,
    knowledge_base_dir: Path | None = None,
    embeddings: Embeddings | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> IngestionReport:
    """Ingest PDF/TXT docs, embed locally, and upsert into the vector store."""
    cfg = settings or get_settings()
    source_dir = knowledge_base_dir or cfg.rag_knowledge_base_dir

    chunks, ids, report = ingest_directory(
        source_dir,
        chunk_size=cfg.rag_chunk_size,
        chunk_overlap=cfg.rag_chunk_overlap,
    )

    store = get_vector_store(
        settings=cfg,
        embeddings=embeddings,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    if reset and hasattr(store, "reset_collection"):
        logger.info("Resetting ChromaDB collection before re-indexing.")
        store.reset_collection()

    if chunks:
        store.add_documents(documents=chunks, ids=ids)
        logger.info("Indexed %d chunks from %d files.", len(chunks), report.files_loaded)
    else:
        logger.warning("No indexable chunks were created from %s.", source_dir)

    return report


def retrieve_documents(
    query: str,
    *,
    top_k: int | None = None,
    metadata_filter: dict[str, Any] | None = None,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    vector_store: VectorStore | None = None,
) -> list[tuple[Document, float]]:
    """Run similarity search with optional metadata filtering and distance scores."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    cfg = settings or get_settings()
    k = top_k or cfg.rag_top_k
    store = vector_store or get_vector_store(settings=cfg, embeddings=embeddings)

    logger.info("RAG similarity search: k=%d filter=%s query=%r", k, metadata_filter, query)
    return store.similarity_search_with_score(query.strip(), k=k, filter=metadata_filter)


def _format_context(results: list[tuple[Document, float]]) -> tuple[str, list[SourceReference]]:
    """Format retrieved chunks into prompt context plus structured citations."""
    blocks: list[str] = []
    sources: list[SourceReference] = []

    for idx, (doc, score) in enumerate(results, start=1):
        source = str(doc.metadata.get("source", "unknown"))
        page_raw = doc.metadata.get("page")
        page = int(page_raw) if isinstance(page_raw, (int, float)) else None
        category = str(doc.metadata.get("category", "general"))
        doc_id = doc.metadata.get("doc_id")
        cite = f"{source}, p.{page}" if page is not None else source

        blocks.append(f"[{idx}] Source: {cite} | Category: {category}\n{doc.page_content}")
        excerpt = doc.page_content[:200].replace("\n", " ").strip()
        if len(doc.page_content) > 200:
            excerpt += "..."

        sources.append(
            SourceReference(
                source=source,
                page=page,
                category=category,
                doc_id=str(doc_id) if doc_id else None,
                score=round(float(score), 4),
                excerpt=excerpt,
            )
        )

    return "\n\n---\n\n".join(blocks), sources


def answer_with_rag(
    question: str,
    *,
    top_k: int | None = None,
    metadata_filter: dict[str, Any] | None = None,
    model: BaseChatModel | None = None,
    settings: Settings | None = None,
    provider_override: LLMProvider | None = None,
    embeddings: Embeddings | None = None,
    vector_store: VectorStore | None = None,
) -> RAGAnswer:
    """Retrieve matching context chunks and generate a source-cited LLM answer."""
    results = retrieve_documents(
        question,
        top_k=top_k,
        metadata_filter=metadata_filter,
        settings=settings,
        embeddings=embeddings,
        vector_store=vector_store,
    )

    if not results:
        return RAGAnswer(
            question=question,
            answer="No relevant accounting policy documents were found in the knowledge base.",
            sources=[],
            filter_used=metadata_filter,
        )

    context_block, sources = _format_context(results)
    llm = model or build_chat_model(settings=settings, provider_override=provider_override)

    response = llm.invoke(
        [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Context excerpts:\n\n{context_block}\n\n"
                    f"Question: {question.strip()}"
                )
            ),
        ]
    )
    content = getattr(response, "content", "")
    answer_text = content if isinstance(content, str) else str(content)

    return RAGAnswer(
        question=question.strip(),
        answer=answer_text,
        sources=sources,
        filter_used=metadata_filter,
    )
