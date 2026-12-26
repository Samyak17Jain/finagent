"""Local embedding model factory powered by ``sentence-transformers``.

Uses ``BAAI/bge-small-en-v1.5`` by default — completely free, runs locally on
CPU, and produces 384-dimensional normalized embeddings suitable for ChromaDB
or PostgreSQL + pgvector.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# BGE v1.5 retrieval models perform best when *queries* include this instruction
# prefix while *documents* are embedded without any prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalBGEEmbeddings(Embeddings):
    """Thin wrapper around ``HuggingFaceEmbeddings`` adding BGE query prefixing."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from langchain_huggingface import HuggingFaceEmbeddings

        self.model_name = model_name
        self._is_bge = "bge-" in model_name.lower()
        logger.info("Loading local embedding model: %s (bge_prefix=%s)", model_name, self._is_bge)
        self._inner = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks without a query instruction prefix."""
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (prepending BGE retrieval instruction if applicable)."""
        prepared = f"{BGE_QUERY_PREFIX}{text}" if self._is_bge else text
        return self._inner.embed_query(prepared)


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = "BAAI/bge-small-en-v1.5") -> Embeddings:
    """Return a cached local embedding model instance."""
    return LocalBGEEmbeddings(model_name=model_name)
