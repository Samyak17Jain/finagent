"""Unit tests for Phase 3 RAG ingestion, chunking, ChromaDB retrieval, and citations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.config.settings import Settings
from app.rag.embeddings import BGE_QUERY_PREFIX
from app.rag.ingestion import ingest_directory, load_documents, split_documents
from app.rag.retrieval import (
    answer_with_rag,
    get_vector_store,
    index_knowledge_base,
    retrieve_documents,
)


class _DeterministicFakeEmbeddings(Embeddings):
    """Lightweight keyword-projection embedder for fast offline ChromaDB tests."""

    _VOCAB = (
        "invoice",
        "approval",
        "threshold",
        "duplicate",
        "reconciliation",
        "bank",
        "fee",
        "saas",
        "card",
        "month",
        "close",
        "checklist",
        "audit",
        "policy",
        "disputed",
        "overdue",
        "refund",
        "wire",
        "receipt",
        "gl",
    )

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [float(lower.count(word)) for word in self._VOCAB]
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0:
            return [1.0 / (len(self._VOCAB) ** 0.5)] * len(self._VOCAB)
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.last_messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.last_messages = messages
        return AIMessage(content=self._reply)


def _write_minimal_pdf(path: Path, lines: list[str]) -> None:
    """Write a valid single-page PDF readable by ``pypdf`` with zero extra deps."""

    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    commands = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(lines):
        if idx == 0:
            commands.append(f"({_esc(line)}) Tj")
        else:
            commands.append(f"T* ({_esc(line)}) Tj")
    commands.append("ET")
    stream = "\n".join(commands).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(buf))


class TestIngestionAndChunking:
    def test_loads_txt_and_pdf_and_skips_empty_or_corrupt(self, tmp_path: Path) -> None:
        (tmp_path / "ap_policy.txt").write_text(
            "Document ID: POL-1\nCategory: accounts_payable\n\nApproval threshold is USD 2,500.",
            encoding="utf-8",
        )
        _write_minimal_pdf(
            tmp_path / "month_end_close_checklist.pdf",
            [
                "Document ID: CHK-004",
                "Category: month_end_close",
                "Close checklist step 1: reconcile bank statement and audit GL codes.",
            ],
        )
        (tmp_path / "empty.txt").write_text("   \n  ", encoding="utf-8")
        (tmp_path / "zero_bytes.txt").write_bytes(b"")
        (tmp_path / "corrupt.pdf").write_bytes(b"NOT A REAL PDF")

        docs, report = load_documents(tmp_path)
        assert report.files_found == 5
        assert report.files_loaded == 2
        assert len(report.files_skipped) == 3
        skipped_names = {name for name, _ in report.files_skipped}
        assert skipped_names == {"empty.txt", "zero_bytes.txt", "corrupt.pdf"}
        assert {d.metadata["file_type"] for d in docs} == {"txt", "pdf"}
        assert {d.metadata["category"] for d in docs} == {"accounts_payable", "month_end_close"}

    def test_split_documents_overlap_validation_and_deterministic_ids(self) -> None:
        doc = Document(
            page_content=("Invoice approval policy sentence. " * 40).strip(),
            metadata={"source": "policy.txt", "page": 1, "category": "accounts_payable"},
        )
        chunks_a, ids_a = split_documents([doc], chunk_size=200, chunk_overlap=40)
        chunks_b, ids_b = split_documents([doc], chunk_size=200, chunk_overlap=40)
        assert len(chunks_a) > 1
        assert ids_a == ids_b

        with pytest.raises(ValueError, match="chunk_overlap"):
            split_documents([doc], chunk_size=100, chunk_overlap=100)

    def test_ingest_directory_handles_all_sample_kb_files(self) -> None:
        kb_dir = Path("app/data/knowledge_base")
        chunks, ids, report = ingest_directory(kb_dir, chunk_size=500, chunk_overlap=80)
        assert report.files_loaded >= 3
        assert report.files_skipped == []
        assert len(chunks) == len(ids) == report.chunks_created
        assert any(c.metadata.get("file_type") == "pdf" for c in chunks)
        assert any(c.metadata.get("file_type") == "txt" for c in chunks)


class TestChromaRetrievalAndRAGAnswer:
    def test_index_filter_and_idempotent_upsert(self, tmp_path: Path) -> None:
        kb_dir = tmp_path / "kb"
        kb_dir.mkdir()
        (kb_dir / "ap_policy.txt").write_text(
            "Document ID: POL-AP-001\nCategory: accounts_payable\n\n"
            "Approval threshold above USD 2500 requires VP of Finance approval for invoice payment.",
            encoding="utf-8",
        )
        (kb_dir / "rec_sop.txt").write_text(
            "Document ID: SOP-REC-002\nCategory: reconciliation\n\n"
            "Short wire fee discrepancy under USD 100 goes to GL account 6120 during bank reconciliation.",
            encoding="utf-8",
        )
        db_dir = tmp_path / "chroma"
        fake_emb = _DeterministicFakeEmbeddings()
        cfg = Settings(
            _env_file=None,
            rag_knowledge_base_dir=kb_dir,
            chroma_persist_dir=db_dir,
            chroma_collection_name="test_kb",
            rag_chunk_size=300,
            rag_chunk_overlap=40,
        )

        report1 = index_knowledge_base(settings=cfg, embeddings=fake_emb, reset=True)
        store = get_vector_store(settings=cfg, embeddings=fake_emb)
        count1 = len(store.get()["ids"])

        # Re-indexing same docs with deterministic IDs should not duplicate entries.
        index_knowledge_base(settings=cfg, embeddings=fake_emb, reset=False)
        count2 = len(store.get()["ids"])
        assert report1.chunks_created == count1 == count2

        filtered = retrieve_documents(
            "bank fee reconciliation",
            top_k=2,
            metadata_filter={"category": "reconciliation"},
            settings=cfg,
            embeddings=fake_emb,
            vector_store=store,
        )
        assert len(filtered) == 1
        assert filtered[0][0].metadata["source"] == "rec_sop.txt"

    def test_answer_with_rag_returns_citations_and_handles_empty_results(self, tmp_path: Path) -> None:
        kb_dir = tmp_path / "kb"
        kb_dir.mkdir()
        (kb_dir / "ap_policy.txt").write_text(
            "Document ID: POL-AP-001\nCategory: accounts_payable\n\n"
            "Invoices above USD 10,000 require CFO approval plus dual bank authorization.",
            encoding="utf-8",
        )
        db_dir = tmp_path / "chroma"
        fake_emb = _DeterministicFakeEmbeddings()
        cfg = Settings(
            _env_file=None,
            rag_knowledge_base_dir=kb_dir,
            chroma_persist_dir=db_dir,
            chroma_collection_name="test_rag_answer",
        )
        index_knowledge_base(settings=cfg, embeddings=fake_emb, reset=True)
        store = get_vector_store(settings=cfg, embeddings=fake_emb)
        fake_llm = _FakeLLM("CFO approval plus dual bank authorization [ap_policy.txt, p.1].")

        rag_ans = answer_with_rag(
            "Who approves invoices above 10,000?",
            top_k=1,
            model=fake_llm,
            settings=cfg,
            embeddings=fake_emb,
            vector_store=store,
        )
        assert "CFO approval" in rag_ans.answer
        assert len(rag_ans.sources) == 1
        assert rag_ans.sources[0].source == "ap_policy.txt"
        assert rag_ans.sources[0].page == 1
        assert "ap_policy.txt" in fake_llm.last_messages[1].content

        empty_ans = answer_with_rag(
            "Unknown policy",
            metadata_filter={"category": "nonexistent_category"},
            model=fake_llm,
            settings=cfg,
            embeddings=fake_emb,
            vector_store=store,
        )
        assert empty_ans.sources == []
        assert "No relevant" in empty_ans.answer

    def test_pgvector_backend_raises_clear_extension_error(self) -> None:
        cfg = Settings(_env_file=None, vector_store_backend="pgvector")
        with pytest.raises(NotImplementedError, match="pgvector"):
            get_vector_store(settings=cfg, embeddings=_DeterministicFakeEmbeddings())

    def test_bge_query_prefix_constant_present(self) -> None:
        assert "searching relevant passages" in BGE_QUERY_PREFIX
