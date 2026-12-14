"""Data models for the CiteGuard hybrid RAG pipeline."""

from dataclasses import dataclass, field
from typing import Literal


ConfidenceLevel = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class DocumentPage:
    """Represents one extracted page or section from an uploaded document."""

    source: str
    page: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """Represents a chunked passage ready for indexing and retrieval."""

    chunk_id: str
    source: str
    page: int
    chunk_index: int
    text: str
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class RetrievalHit:
    """A retrieved chunk along with lexical, semantic, and fused RRF scores."""

    chunk: TextChunk
    bm25_score: float
    dense_score: float
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


@dataclass(frozen=True)
class Citation:
    """Verified or claimed citation linking an answer back to a source chunk."""

    chunk_id: str
    source: str
    page: int
    quote: str
    verified: bool = True


@dataclass(frozen=True)
class PipelineMetrics:
    """Latency and grounding metrics captured per query."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float
    top_rrf_score: float
    top_dense_score: float
    top_bm25_score: float
    verified_citations: int
    total_citations: int
    retrieval_mode: str


@dataclass
class RAGResponse:
    """Structured grounded output returned by the RAG pipeline."""

    answer: str
    grounded: bool
    confidence: ConfidenceLevel
    citations: list[Citation] = field(default_factory=list)
    follow_up_questions: list[str] = field(default_factory=list)
    hits: list[RetrievalHit] = field(default_factory=list)
    metrics: PipelineMetrics | None = None
    raw_json: str = ""
