"""Hybrid retrieval engine: Okapi BM25 + Dense Vector Cosine + Reciprocal Rank Fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from typing import Any, Protocol

import httpx

from rag.models import RetrievalHit, TextChunk


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
        "were", "will", "with", "this", "these", "those", "or", "if", "not",
        "but", "can", "could", "should", "would", "do", "does", "did", "what",
        "which", "who", "whom", "how", "when", "where", "why",
    }
)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or tokens


def cosine_similarity(vec_a: tuple[float, ...] | list[float], vec_b: tuple[float, ...] | list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingBackend(Protocol):
    """Interface for dense vector embedders."""

    mode_label: str

    def fit_and_embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Generate embedding vectors for indexed document chunks."""

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Generate an embedding vector for a search query."""


class LocalTfidfEmbedder:
    """Pure-Python TF-IDF + char-trigram vector embedder (zero API cost / offline safe)."""

    mode_label = "Local TF-IDF + Subword Vectors"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: list[float] = []

    @staticmethod
    def _weighted_features(text: str) -> dict[str, float]:
        words = tokenize(text)
        weights: dict[str, float] = {}
        word_counts = Counter(words)
        for word, count in word_counts.items():
            weights[f"w:{word}"] = 1.0 + math.log(count)

        # Add lightly weighted character trigrams for morphological variants (e.g., chunk/chunking).
        tri_counts: Counter[str] = Counter()
        for word in words:
            if len(word) >= 5:
                padded = f"<{word}>"
                tri_counts.update(padded[i : i + 3] for i in range(len(padded) - 2))
        for tri, count in tri_counts.items():
            weights[f"t:{tri}"] = 0.2 * (1.0 + math.log(count))
        return weights

    def _vectorize(self, text: str) -> tuple[float, ...]:
        if not self._vocab:
            return ()
        feats = self._weighted_features(text)
        if not feats:
            return tuple(0.0 for _ in self._vocab)
        vec = [0.0] * len(self._vocab)
        for feat, tf_weight in feats.items():
            idx = self._vocab.get(feat)
            if idx is not None:
                vec[idx] = tf_weight * self._idf[idx]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return tuple(vec)

    def fit_and_embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        n_docs = len(texts)
        if n_docs == 0:
            self._vocab = {}
            self._idf = []
            return []

        df: Counter[str] = Counter()
        for text in texts:
            df.update(self._weighted_features(text).keys())

        sorted_terms = sorted(df.keys())
        self._vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        self._idf = [math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0 for term in sorted_terms]
        return [self._vectorize(text) for text in texts]

    def embed_query(self, query: str) -> tuple[float, ...]:
        return self._vectorize(query)


class GeminiEmbedder:
    """Dense semantic embedder powered by the official Google GenAI SDK."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        from google import genai  # Local import keeps offline unit tests fast.

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.mode_label = f"Gemini Semantic Embeddings ({model})"

    def fit_and_embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        embeddings: list[tuple[float, ...]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._client.models.embed_content(
                model=self._model,
                contents=batch,
            )
            for item in response.embeddings:
                embeddings.append(tuple(float(x) for x in item.values))
        return embeddings

    def embed_query(self, query: str) -> tuple[float, ...]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=query,
        )
        return tuple(float(x) for x in response.embeddings[0].values)


class OpenAICompatibleEmbedder:
    """Dense semantic embedder for OpenAI-compatible /embeddings endpoints (e.g., OpenRouter)."""

    def __init__(
        self,
        api_key: str,
        model: str = "nvidia/nemotron-3.5-embed-1b:free",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 30.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.api_key = api_key
        self._model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self.mode_label = f"OpenRouter Semantic Embeddings ({model})"

    @staticmethod
    def parse_embeddings_payload(payload: dict[str, Any]) -> list[tuple[float, ...]]:
        """Extract ordered embedding vectors from an OpenAI-compatible response payload."""
        items = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        return [tuple(float(x) for x in item["embedding"]) for item in items]

    def _embed_inputs(self, inputs: list[str]) -> list[tuple[float, ...]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self._model, "input": inputs},
            )
            resp.raise_for_status()
            return self.parse_embeddings_payload(resp.json())

    def fit_and_embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        vectors: list[tuple[float, ...]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            vectors.extend(self._embed_inputs(texts[start : start + batch_size]))
        return vectors

    def embed_query(self, query: str) -> tuple[float, ...]:
        vectors = self._embed_inputs([query])
        return vectors[0] if vectors else ()


class BM25Index:
    """Okapi BM25 lexical index implemented in pure Python."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}

    def build(self, texts: list[str]) -> None:
        n_docs = len(texts)
        self._doc_tokens = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for text in texts:
            toks = tokenize(text)
            counts = Counter(toks)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(toks))
            df.update(counts.keys())

        self._avg_dl = (sum(self._doc_lens) / n_docs) if n_docs > 0 else 0.0
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        if not self._doc_tokens:
            return []
        q_tokens = tokenize(query)
        scores = [0.0] * len(self._doc_tokens)
        avg_dl = self._avg_dl or 1.0

        for idx, doc_counts in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx]
            total = 0.0
            for term in q_tokens:
                tf = doc_counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                total += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores[idx] = total
        return scores


class HybridRetriever:
    """Combines BM25 lexical search and dense cosine similarity via Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedder: EmbeddingBackend | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        min_dense_rank_score: float = 0.12,
    ) -> None:
        self.embedder: EmbeddingBackend = embedder or LocalTfidfEmbedder()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.min_dense_rank_score = min_dense_rank_score
        self._bm25 = BM25Index()
        self._chunks: list[TextChunk] = []

    @property
    def chunks(self) -> list[TextChunk]:
        return self._chunks

    @property
    def retrieval_mode(self) -> str:
        return f"Hybrid (BM25 + {self.embedder.mode_label})"

    def index(self, chunks: list[TextChunk]) -> None:
        """Index text chunks for both lexical BM25 and dense vector retrieval."""
        if not chunks:
            self._chunks = []
            self._bm25.build([])
            return

        texts = [c.text for c in chunks]
        self._bm25.build(texts)
        vectors = self.embedder.fit_and_embed_documents(texts)
        self._chunks = [
            replace(chunk, embedding=vec) for chunk, vec in zip(chunks, vectors)
        ]

    def search(self, query: str, top_k: int = 4) -> list[RetrievalHit]:
        """Retrieve top_k chunks ranked by weighted Reciprocal Rank Fusion."""
        if not self._chunks or not query.strip() or top_k <= 0:
            return []

        bm25_scores = self._bm25.score_all(query)
        query_vec = self.embedder.embed_query(query)
        dense_scores = [
            cosine_similarity(query_vec, chunk.embedding or ())
            for chunk in self._chunks
        ]

        # Rank only chunks with positive evidence so unrelated chunks get no rank boost.
        bm25_ranked = sorted(
            (i for i, s in enumerate(bm25_scores) if s > 0.0),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        dense_ranked = sorted(
            (i for i, s in enumerate(dense_scores) if s >= self.min_dense_rank_score),
            key=lambda i: dense_scores[i],
            reverse=True,
        )

        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        dense_rank_map = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self._chunks):
            b_rank = bm25_rank_map.get(idx)
            d_rank = dense_rank_map.get(idx)
            rrf = 0.0
            if b_rank is not None:
                rrf += self.bm25_weight / (self.rrf_k + b_rank)
            if d_rank is not None:
                rrf += self.dense_weight / (self.rrf_k + d_rank)

            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    bm25_score=bm25_scores[idx],
                    dense_score=dense_scores[idx],
                    rrf_score=rrf,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                )
            )

        hits.sort(
            key=lambda h: (h.rrf_score, h.dense_score, h.bm25_score),
            reverse=True,
        )
        return hits[:top_k]
