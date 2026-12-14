"""Unit and integration tests for CiteGuard RAG backend."""

from __future__ import annotations

import io
import json

from pathlib import Path

import pytest

from rag.chunker import chunk_pages, split_text_with_overlap
from rag.llm import parse_rag_json
from rag.models import DocumentPage
from rag.parser import parse_text_bytes, parse_uploaded_file
from rag.pipeline import RAGPipeline
from rag.retriever import HybridRetriever, OpenAICompatibleEmbedder


class FakeLLM:
    """Deterministic stub LLM backend for offline testing."""

    def __init__(self, payload: dict | str) -> None:
        self.payload = payload
        self.called = False

    def generate_grounded_json(self, system_prompt: str, user_prompt: str) -> str:
        self.called = True
        if isinstance(self.payload, str):
            return self.payload
        return json.dumps(self.payload)


def test_split_text_with_overlap_validation_and_segments() -> None:
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=100, chunk_overlap=100)

    text = (
        "Sentence one explains chunking. Sentence two explains overlap. "
        "Sentence three describes BM25 scoring. Sentence four covers RRF fusion."
    )
    chunks = split_text_with_overlap(text, chunk_size=70, chunk_overlap=15)
    assert len(chunks) >= 2
    assert all(len(c) <= 75 for c in chunks)


def test_parser_handles_markdown_and_rejects_unknown_extension() -> None:
    pages = parse_text_bytes(b"Hello\r\n\r\n\r\nWorld", "notes.md")
    assert len(pages) == 1
    assert pages[0].page == 1
    assert pages[0].text == "Hello\n\nWorld"

    with pytest.raises(ValueError, match="Unsupported file"):
        parse_uploaded_file(io.BytesIO(b"data"), "image.exe")


def test_hybrid_retriever_ranks_relevant_chunk_first_and_scores_unrelated_zero() -> None:
    pages = [
        DocumentPage(
            source="handbook.md",
            page=1,
            text="NovaMind AI Labs pays a monthly stipend of PKR 75,000 for 12 weeks.",
        ),
        DocumentPage(
            source="handbook.md",
            page=2,
            text="Hybrid search combines Okapi BM25 lexical matching and dense cosine vectors via RRF.",
        ),
    ]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)
    retriever = HybridRetriever()
    retriever.index(chunks)

    hits = retriever.search("What is the monthly internship stipend?", top_k=2)
    assert len(hits) == 2
    assert "75,000" in hits[0].chunk.text
    assert hits[0].rrf_score > 0.0
    assert hits[0].bm25_score > 0.0

    unrelated_hits = retriever.search("banana pineapple volcano rocket", top_k=2)
    assert unrelated_hits[0].bm25_score == 0.0
    assert unrelated_hits[0].rrf_score == 0.0

    subword_only_hits = retriever.search("quantum entanglement superconductors mars", top_k=2)
    assert subword_only_hits[0].bm25_score == 0.0
    assert subword_only_hits[0].rrf_score < hits[0].rrf_score


def test_parse_rag_json_handles_fences_and_fallback() -> None:
    fenced = 'Sure!\n```json\n{"answer": "42", "grounded": true, "confidence": "high", "citations": []}\n```'
    parsed = parse_rag_json(fenced)
    assert parsed["answer"] == "42"
    assert parsed["grounded"] is True

    plain = parse_rag_json("Plain fallback text without json")
    assert plain["grounded"] is False
    assert "Plain fallback text" in plain["answer"]

    malformed = (
        '{ "answer": "Based on the provided documents, the horror movie available in the '
        'catalog is "The Winter Signal" (Movie ID: NSP-0016), directed by Gareth Snow.", '
        '"grounded": true, "confidence": "high", '
        '"citations": [ { "chunk_id": "fictional_movie_studio_r_p1_c21", '
        '"source": "fictional_movie_studio_rag_knowledge_base.txt", "page": 1, '
        '"quote": "MOVIE ID: NSP-0016 TITLE: "The Winter Signal" GENRE: Horror" } ], '
        '"follow_up_questions": [ { "What are the key themes of The Winter Signal?" }, '
        '{ "Who are the cast members of The Winter Signal?" } ] }'
    )
    recovered = parse_rag_json(malformed)
    assert recovered["grounded"] is True
    assert recovered["confidence"] == "high"
    assert '"The Winter Signal"' in recovered["answer"]
    assert len(recovered["citations"]) == 1
    assert recovered["citations"][0]["chunk_id"] == "fictional_movie_studio_r_p1_c21"
    assert recovered["follow_up_questions"] == [
        "What are the key themes of The Winter Signal?",
        "Who are the cast members of The Winter Signal?",
    ]


def test_pipeline_verifies_valid_citations_and_downgrades_fake_citations() -> None:
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=50)
    pipeline.ingest_pages(
        [
            DocumentPage(
                source="policy.md",
                page=1,
                text="Chunk size must be 750 characters with 120 characters overlap.",
            )
        ]
    )
    chunk_id = pipeline.chunks[0].chunk_id

    valid_llm = FakeLLM(
        {
            "answer": "Recommended chunk size is 750 characters with 120 overlap.",
            "grounded": True,
            "confidence": "high",
            "citations": [
                {
                    "chunk_id": chunk_id,
                    "source": "policy.md",
                    "page": 1,
                    "quote": "Chunk size must be 750 characters",
                }
            ],
            "follow_up_questions": ["What retrieval method is used?"],
        }
    )
    resp = pipeline.answer_question("What is the chunk size?", llm=valid_llm)
    assert valid_llm.called is True
    assert resp.grounded is True
    assert resp.confidence == "high"
    assert resp.metrics is not None
    assert resp.metrics.verified_citations == 1

    # Hallucinated citation ID must automatically downgrade grounded status.
    fake_cite_llm = FakeLLM(
        {
            "answer": "Claiming something with fake citation.",
            "grounded": True,
            "confidence": "high",
            "citations": [
                {
                    "chunk_id": "nonexistent_p99_c0",
                    "source": "fake.pdf",
                    "page": 99,
                    "quote": "made up",
                }
            ],
        }
    )
    bad_resp = pipeline.answer_question("What is the chunk size?", llm=fake_cite_llm)
    assert bad_resp.grounded is False
    assert bad_resp.confidence == "low"
    assert bad_resp.metrics is not None
    assert bad_resp.metrics.verified_citations == 0


def test_pipeline_short_circuits_unrelated_query_without_calling_llm() -> None:
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=50)
    pipeline.ingest_pages(
        [
            DocumentPage(
                source="policy.md",
                page=1,
                text="Interns work Monday to Wednesday in-office and Thursday to Friday remote.",
            )
        ]
    )
    llm = FakeLLM({"answer": "Should never be reached", "grounded": True})
    resp = pipeline.answer_question("banana pineapple volcano rocket", llm=llm)
    assert llm.called is False
    assert resp.grounded is False
    assert resp.confidence == "low"


def test_sample_handbook_ingestion_and_retrieval() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "sample_docs" / "genai_internship_handbook.md"
    assert sample_path.exists()

    pipeline = RAGPipeline(chunk_size=750, chunk_overlap=120)
    chunk_count = pipeline.ingest_file_paths([sample_path])
    assert chunk_count >= 2
    assert pipeline.document_names == ["genai_internship_handbook.md"]

    hits, elapsed_ms = pipeline.retrieve("What is the monthly stipend?", top_k=3)
    assert elapsed_ms >= 0.0
    assert len(hits) >= 1
    assert any("75,000" in h.chunk.text for h in hits)


def test_openai_compatible_embedder_parses_out_of_order_indices() -> None:
    payload = {
        "data": [
            {"index": 1, "embedding": [0.4, 0.5]},
            {"index": 0, "embedding": [0.1, 0.2]},
        ]
    }
    vectors = OpenAICompatibleEmbedder.parse_embeddings_payload(payload)
    assert vectors == [(0.1, 0.2), (0.4, 0.5)]

