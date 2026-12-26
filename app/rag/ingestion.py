"""Document loading, text extraction, metadata tagging, and chunking for RAG.

Supports ``.txt`` and ``.pdf`` files inside the configured knowledge-base
directory, gracefully skipping empty or unreadable files and reporting what
happened in a structured ``IngestionReport``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

_DOC_ID_RE = re.compile(r"Document ID:\s*([A-Z0-9-]+)", re.IGNORECASE)
_CATEGORY_RE = re.compile(r"Category:\s*([a-z0-9_ -]+)", re.IGNORECASE)


@dataclass
class IngestionReport:
    """Summary of documents loaded, skipped, and chunked."""

    files_found: int = 0
    files_loaded: int = 0
    files_skipped: list[tuple[str, str]] = field(default_factory=list)
    pages_extracted: int = 0
    chunks_created: int = 0


def _infer_metadata(path: Path, full_text: str, page: int | None = None) -> dict[str, str | int]:
    """Derive clean filterable metadata from file name and header text."""
    doc_id_match = _DOC_ID_RE.search(full_text)
    cat_match = _CATEGORY_RE.search(full_text)

    if cat_match:
        category = cat_match.group(1).strip().lower().replace(" ", "_")
    else:
        stem = path.stem.lower()
        if "reconcil" in stem:
            category = "reconciliation"
        elif "close" in stem or "checklist" in stem:
            category = "month_end_close"
        elif "expense" in stem or "saas" in stem:
            category = "expense_policy"
        elif "ap" in stem or "invoice" in stem:
            category = "accounts_payable"
        else:
            category = "general"

    metadata: dict[str, str | int] = {
        "source": path.name,
        "file_type": path.suffix.lstrip(".").lower(),
        "category": category,
    }
    if doc_id_match:
        metadata["doc_id"] = doc_id_match.group(1).upper()
    if page is not None:
        metadata["page"] = page
    return metadata


def _load_txt_file(path: Path) -> list[Document]:
    """Read a UTF-8 TXT file (with latin-1 fallback) into a single Document."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("empty text file")

    return [Document(page_content=cleaned, metadata=_infer_metadata(path, cleaned, page=1))]


def _load_pdf_file(path: Path) -> list[Document]:
    """Extract non-empty pages from a PDF file using ``pypdf``."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs: list[Document] = []
    header_hint = ""

    for page_index, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if not extracted:
            continue
        if not header_hint:
            header_hint = extracted
        metadata = _infer_metadata(path, header_hint, page=page_index)
        docs.append(Document(page_content=extracted, metadata=metadata))

    if not docs:
        raise ValueError("PDF contains no extractable text")
    return docs


def load_documents(directory: Path) -> tuple[list[Document], IngestionReport]:
    """Load all supported PDF/TXT files from ``directory`` safely."""
    report = IngestionReport()
    if not directory.exists():
        raise FileNotFoundError(f"Knowledge-base directory not found: {directory}")

    candidate_files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    report.files_found = len(candidate_files)
    documents: list[Document] = []

    for path in candidate_files:
        try:
            if path.stat().st_size == 0:
                raise ValueError("file is 0 bytes")
            if path.suffix.lower() == ".txt":
                docs = _load_txt_file(path)
            else:
                docs = _load_pdf_file(path)
        except Exception as exc:
            logger.warning("Skipping unreadable/empty document %s: %s", path.name, exc)
            report.files_skipped.append((path.name, str(exc)))
            continue

        documents.extend(docs)
        report.files_loaded += 1
        report.pages_extracted += len(docs)
        logger.info("Loaded %s (%d page(s))", path.name, len(docs))

    return documents, report


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> tuple[list[Document], list[str]]:
    """Split documents into overlapping chunks with deterministic SHA-256 IDs."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        page = str(chunk.metadata.get("page", 1))
        chunk.metadata["chunk_index"] = idx
        digest = hashlib.sha256(f"{source}:{page}:{idx}:{chunk.page_content}".encode("utf-8")).hexdigest()[:16]
        ids.append(f"{source}-p{page}-c{idx}-{digest}")

    return chunks, ids


def ingest_directory(
    directory: Path,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> tuple[list[Document], list[str], IngestionReport]:
    """Load, validate, and chunk all PDF/TXT documents from ``directory``."""
    docs, report = load_documents(directory)
    if not docs:
        return [], [], report

    chunks, ids = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    report.chunks_created = len(chunks)
    return chunks, ids, report
