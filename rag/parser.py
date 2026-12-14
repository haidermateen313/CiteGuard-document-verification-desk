"""Document parsers for PDF, Markdown, and plain text files."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

from rag.models import DocumentPage


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def parse_pdf_bytes(data: bytes, source_name: str) -> list[DocumentPage]:
    """Extract non-empty text pages from PDF bytes."""
    reader = PdfReader(io.BytesIO(data))
    pages: list[DocumentPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = clean_text(page.extract_text() or "")
        if extracted:
            pages.append(DocumentPage(source=source_name, page=idx, text=extracted))
    return pages


def parse_text_bytes(data: bytes, source_name: str) -> list[DocumentPage]:
    """Decode UTF-8/Latin-1 text or markdown content into logical sections."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("latin-1", errors="replace")

    cleaned = clean_text(decoded)
    if not cleaned:
        return []
    return [DocumentPage(source=source_name, page=1, text=cleaned)]


def parse_uploaded_file(file_obj: BinaryIO, filename: str) -> list[DocumentPage]:
    """Parse an uploaded binary stream based on its file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file '{filename}'. Supported types: {supported}")

    data = file_obj.read()
    if suffix == ".pdf":
        return parse_pdf_bytes(data, filename)
    return parse_text_bytes(data, filename)


def parse_file_path(path: str | Path) -> list[DocumentPage]:
    """Parse a local file from disk."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        return parse_uploaded_file(fh, file_path.name)
