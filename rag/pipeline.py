"""End-to-end CiteGuard RAG pipeline orchestrating ingestion, retrieval, generation, and citation audit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import BinaryIO

from rag.chunker import chunk_pages
from rag.llm import SYSTEM_PROMPT, LLMBackend, build_user_prompt, parse_rag_json
from rag.models import (
    Citation,
    ConfidenceLevel,
    DocumentPage,
    PipelineMetrics,
    RAGResponse,
    RetrievalHit,
    TextChunk,
)
from rag.parser import parse_file_path, parse_uploaded_file
from rag.retriever import EmbeddingBackend, HybridRetriever


class RAGPipeline:
    """Modular hybrid RAG pipeline with citation verification and anti-hallucination guardrails."""

    def __init__(
        self,
        chunk_size: int = 750,
        chunk_overlap: int = 120,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        embedder: EmbeddingBackend | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever = HybridRetriever(
            embedder=embedder,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )
        self.pages: list[DocumentPage] = []
        self.chunks: list[TextChunk] = []

    @property
    def document_names(self) -> list[str]:
        return sorted({p.source for p in self.pages})

    def ingest_pages(self, pages: list[DocumentPage]) -> int:
        """Chunk and index pre-parsed DocumentPage objects."""
        self.pages = pages
        self.chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.retriever.index(self.chunks)
        return len(self.chunks)

    def ingest_uploaded_files(self, files: list[tuple[BinaryIO, str]]) -> int:
        """Parse, chunk, and index uploaded binary file streams."""
        all_pages: list[DocumentPage] = []
        for file_obj, filename in files:
            all_pages.extend(parse_uploaded_file(file_obj, filename))
        return self.ingest_pages(all_pages)

    def ingest_file_paths(self, paths: list[str | Path]) -> int:
        """Parse, chunk, and index local files from disk."""
        all_pages: list[DocumentPage] = []
        for path in paths:
            all_pages.extend(parse_file_path(path))
        return self.ingest_pages(all_pages)

    def retrieve(self, query: str, top_k: int = 4) -> tuple[list[RetrievalHit], float]:
        """Run hybrid retrieval and return hits plus elapsed milliseconds."""
        t0 = time.perf_counter()
        hits = self.retriever.search(query, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, elapsed_ms

    @staticmethod
    def _verify_citations(
        raw_citations: object,
        hits: list[RetrievalHit],
    ) -> list[Citation]:
        if not isinstance(raw_citations, list):
            return []

        hit_by_id = {h.chunk.chunk_id: h.chunk for h in hits}
        verified_list: list[Citation] = []
        seen: set[tuple[str, str]] = set()

        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("chunk_id", "")).strip()
            quote = str(item.get("quote", "")).strip()
            if not chunk_id:
                continue

            dedupe_key = (chunk_id, quote)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            matched_chunk = hit_by_id.get(chunk_id)
            if matched_chunk is not None:
                verified_list.append(
                    Citation(
                        chunk_id=chunk_id,
                        source=matched_chunk.source,
                        page=matched_chunk.page,
                        quote=quote or matched_chunk.text[:180],
                        verified=True,
                    )
                )
            else:
                page_val = item.get("page", 1)
                try:
                    page_int = int(page_val)
                except (TypeError, ValueError):
                    page_int = 1
                verified_list.append(
                    Citation(
                        chunk_id=chunk_id,
                        source=str(item.get("source", "unknown")),
                        page=page_int,
                        quote=quote,
                        verified=False,
                    )
                )
        return verified_list

    def answer_question(
        self,
        question: str,
        llm: LLMBackend,
        top_k: int = 4,
        chat_history: list[dict[str, str]] | None = None,
        min_dense_floor: float = 0.05,
    ) -> RAGResponse:
        """Retrieve relevant chunks, generate a grounded response, and audit citations."""
        if not self.chunks:
            return RAGResponse(
                answer="No documents are indexed yet. Upload a PDF/TXT/MD file or load the sample handbook first.",
                grounded=False,
                confidence="low",
            )

        hits, retrieval_ms = self.retrieve(question, top_k=top_k)
        top_hit = hits[0] if hits else None
        top_rrf = top_hit.rrf_score if top_hit else 0.0
        top_dense = max((h.dense_score for h in hits), default=0.0)
        top_bm25 = max((h.bm25_score for h in hits), default=0.0)

        # Guardrail: short-circuit when retrieval finds zero lexical or semantic evidence.
        if not hits or top_rrf == 0.0 or (top_bm25 == 0.0 and top_dense < min_dense_floor):
            metrics = PipelineMetrics(
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=retrieval_ms,
                top_rrf_score=top_rrf,
                top_dense_score=top_dense,
                top_bm25_score=top_bm25,
                verified_citations=0,
                total_citations=0,
                retrieval_mode=self.retriever.retrieval_mode,
            )
            return RAGResponse(
                answer=(
                    "I could not find relevant evidence for this question in the uploaded documents. "
                    "Try rephrasing your question or uploading a document that covers this topic."
                ),
                grounded=False,
                confidence="low",
                citations=[],
                follow_up_questions=[],
                hits=hits,
                metrics=metrics,
            )

        user_prompt = build_user_prompt(question, hits, chat_history=chat_history)
        t_gen = time.perf_counter()
        raw_text = llm.generate_grounded_json(SYSTEM_PROMPT, user_prompt)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        parsed = parse_rag_json(raw_text)
        citations = self._verify_citations(parsed.get("citations"), hits)
        verified_count = sum(1 for c in citations if c.verified)

        raw_conf = str(parsed.get("confidence", "low")).lower()
        confidence: ConfidenceLevel = (
            raw_conf if raw_conf in {"high", "medium", "low"} else "low"
        )  # type: ignore[assignment]
        grounded = bool(parsed.get("grounded", False))

        # Downgrade grounded status if model claimed citations that do not exist in hits.
        if grounded and citations and verified_count == 0:
            grounded = False
            confidence = "low"

        follow_ups = parsed.get("follow_up_questions")
        clean_follow_ups = (
            [str(q).strip() for q in follow_ups if str(q).strip()][:3]
            if isinstance(follow_ups, list)
            else []
        )

        metrics = PipelineMetrics(
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=retrieval_ms + generation_ms,
            top_rrf_score=top_rrf,
            top_dense_score=top_dense,
            top_bm25_score=top_bm25,
            verified_citations=verified_count,
            total_citations=len(citations),
            retrieval_mode=self.retriever.retrieval_mode,
        )

        return RAGResponse(
            answer=str(parsed.get("answer", "")).strip()
            or "No answer text returned by model.",
            grounded=grounded,
            confidence=confidence,
            citations=citations,
            follow_up_questions=clean_follow_ups,
            hits=hits,
            metrics=metrics,
            raw_json=raw_text,
        )
