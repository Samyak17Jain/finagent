"""Public RAG pipeline exports for Phase 3."""

from app.rag.embeddings import LocalBGEEmbeddings, get_embedding_model
from app.rag.ingestion import IngestionReport, ingest_directory, load_documents, split_documents
from app.rag.retrieval import (
    RAGAnswer,
    SourceReference,
    answer_with_rag,
    get_vector_store,
    index_knowledge_base,
    retrieve_documents,
)

__all__ = [
    "IngestionReport",
    "LocalBGEEmbeddings",
    "RAGAnswer",
    "SourceReference",
    "answer_with_rag",
    "get_embedding_model",
    "get_vector_store",
    "index_knowledge_base",
    "ingest_directory",
    "load_documents",
    "retrieve_documents",
    "split_documents",
]
