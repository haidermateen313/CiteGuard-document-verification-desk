"""Sentence-aware sliding-window chunker for RAG indexing."""

from __future__ import annotations

import re

from rag.models import DocumentPage, TextChunk


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _slugify_source(source: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", source).strip("_").lower()
    return stem[:24] or "doc"


def split_text_with_overlap(
    text: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            window = cleaned[start:end]
            split_pos = -1

            # Prefer breaking on a sentence or paragraph boundary in the latter half.
            for match in _SENTENCE_BREAK.finditer(window):
                if match.start() >= chunk_size // 2:
                    split_pos = match.end()

            # Fall back to last whitespace boundary to avoid cutting words in half.
            if split_pos == -1:
                ws_pos = window.rfind(" ")
                if ws_pos > chunk_size // 3:
                    split_pos = ws_pos + 1

            if split_pos > 0:
                end = start + split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Convert extracted document pages into indexed TextChunk objects."""
    chunks: list[TextChunk] = []
    for page_obj in pages:
        slug = _slugify_source(page_obj.source)
        segments = split_text_with_overlap(
            page_obj.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, segment in enumerate(segments):
            chunk_id = f"{slug}_p{page_obj.page}_c{idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    source=page_obj.source,
                    page=page_obj.page,
                    chunk_index=idx,
                    text=segment,
                )
            )
    return chunks
