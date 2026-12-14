"""CiteGuard RAG — Grounded Hybrid-Search Document Assistant (Streamlit UI)."""

from __future__ import annotations

import html
import io
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.llm import GeminiLLM, LLMBackend, OpenAICompatibleLLM, parse_rag_json
from rag.models import RAGResponse, RetrievalHit
from rag.pipeline import RAGPipeline
from rag.retriever import (
    EmbeddingBackend,
    GeminiEmbedder,
    LocalTfidfEmbedder,
    OpenAICompatibleEmbedder,
)


load_dotenv()

SAMPLE_DOC_PATH = Path(__file__).parent / "sample_docs" / "genai_internship_handbook.md"

SAMPLE_PROMPTS = [
    "What is the internship stipend and hybrid schedule?",
    "What chunk size, overlap, and RRF parameters are recommended?",
    "How does NovaMind prevent prompt injection and hallucination?",
    "What is NovaMind's policy on Mars colony deployments?",  # Out-of-scope guardrail test
]


st.set_page_config(
    page_title="CiteGuard RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --ink: #0F172A;
            --muted: #475569;
            --canvas: #F8FAFC;
            --surface: #FFFFFF;
            --track: #EEF2F6;
            --line: #E2E8F0;
            --accent: #0F766E;
            --accent-hover: #0D655E;
            --accent-soft: #F0FDFA;
            --warn: #B45309;
            --warn-soft: #FEF3C7;
        }
        html, body, .stApp, button, input, textarea {
            font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            -webkit-font-smoothing: antialiased;
        }
        .stApp { background: var(--canvas); color: var(--ink); }
        header[data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.88);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--line);
        }
        .block-container { max-width: 1040px; padding-top: 2.25rem; padding-bottom: 6rem; }

        /* Left-aligned editorial header */
        .desk-header { margin-bottom: 1.35rem; padding-bottom: 1.1rem; border-bottom: 1px solid var(--line); }
        .desk-header h1 {
            font-size: clamp(1.85rem, 3.2vw, 2.5rem);
            font-weight: 700; letter-spacing: -0.03em; line-height: 1.12;
            margin: 0; padding: 0; color: var(--ink);
        }
        .desk-header p {
            font-size: 1rem; line-height: 1.55; color: var(--muted);
            max-width: 62ch; margin: 0.45rem 0 0;
        }

        /* Single unified status strip instead of 4 separate shadow boxes */
        .status-strip {
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 10px; margin-bottom: 1.1rem; overflow: hidden;
        }
        .status-cell { padding: 0.8rem 1rem; border-right: 1px solid var(--line); }
        .status-cell:last-child { border-right: none; }
        .status-label { font-size: 0.78rem; font-weight: 500; color: var(--muted); margin-bottom: 0.2rem; }
        .status-value { font-size: 1.15rem; font-weight: 600; letter-spacing: -0.015em; color: var(--ink); }

        /* Segmented navigation tabs (Streamlit 1.68 React Aria + BaseWeb fallback) */
        [data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {
            width: fit-content !important; max-width: 100%;
            margin: 0.25rem 0 1.15rem !important;
            padding: 3px !important; gap: 3px !important;
            background: var(--track) !important;
            border-radius: 10px !important;
            border: 1px solid var(--line) !important;
            box-shadow: none !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"],
        [data-testid="stTabs"] [role="tab"],
        .stTabs [data-baseweb="tab"] {
            height: 2.2rem !important;
            padding: 0 1.05rem !important;
            margin: 0 !important;
            border-radius: 7px !important;
            border: none !important;
            background: transparent !important;
            color: var(--muted) !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            outline: none !important;
            box-shadow: none !important;
            transition: background 0.14s ease, color 0.14s ease !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:hover,
        [data-testid="stTabs"] [role="tab"]:hover,
        .stTabs [data-baseweb="tab"]:hover {
            color: var(--ink) !important;
            background: rgba(255, 255, 255, 0.55) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
        [data-testid="stTabs"] [role="tab"][aria-selected="true"],
        .stTabs [aria-selected="true"] {
            background: var(--surface) !important;
            color: var(--ink) !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:focus:not(:focus-visible),
        [data-testid="stTabs"] [role="tab"]:focus:not(:focus-visible) {
            outline: none !important;
            box-shadow: none !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"]:focus:not(:focus-visible) {
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:focus-visible,
        [data-testid="stTabs"] [role="tab"]:focus-visible {
            outline: none !important;
            box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.35) !important;
        }
        [data-testid="stTabs"] .react-aria-SelectionIndicator,
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
            opacity: 0 !important;
        }

        /* Crisp architectural buttons with zero boxy click outline */
        .stButton > button {
            border-radius: 8px !important;
            border: 1px solid var(--line) !important;
            background: var(--surface) !important;
            color: var(--ink) !important;
            min-height: 2.55rem;
            padding: 0.45rem 0.9rem !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            box-shadow: none !important;
            outline: none !important;
            transition: border-color 0.14s ease, background 0.14s ease, color 0.14s ease !important;
        }
        .stButton > button:hover {
            border-color: var(--accent) !important;
            background: var(--accent-soft) !important;
            color: var(--accent) !important;
        }
        .stButton > button:focus:not(:focus-visible),
        .stButton > button:focus {
            outline: none !important;
            border-color: var(--line) !important;
            box-shadow: none !important;
        }
        .stButton > button:focus-visible {
            outline: none !important;
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.25) !important;
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: var(--accent) !important;
            border-color: var(--accent) !important;
            color: #FFFFFF !important;
            justify-content: center !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background: var(--accent-hover) !important;
            border-color: var(--accent-hover) !important;
            color: #FFFFFF !important;
        }

        /* Sidebar, inputs, chat surfaces */
        section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
        [data-testid="stFileUploaderDropzone"] { border: 1px dashed #CBD5E1; border-radius: 10px; background: var(--canvas); }
        [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); }
        [data-baseweb="input"], [data-baseweb="select"] > div { border-radius: 8px !important; }
        [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.18) !important;
        }
        [data-testid="stExpander"] details { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
        [data-testid="stChatMessage"] {
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 12px; padding: 1rem 1.15rem; max-width: 78ch;
        }
        [data-testid="stChatInput"] > div {
            border-radius: 12px !important; background: var(--surface) !important;
            border: 1px solid #CBD5E1 !important; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
        }
        [data-testid="stChatInput"] > div:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.18) !important;
        }

        /* Focal point: verification status bar + annotated citation evidence cards */
        .answer-header {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
            gap: 0.5rem; padding-bottom: 0.65rem; margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--line);
        }
        .badge-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; }
        .badge { display: inline-flex; align-items: center; gap: 0.3rem; padding: 0.22rem 0.6rem; border-radius: 6px; font-size: 0.76rem; font-weight: 600; }
        .badge-grounded { background: var(--accent-soft); color: var(--accent); border: 1px solid rgba(15, 118, 110, 0.25); }
        .badge-guardrail { background: var(--warn-soft); color: var(--warn); border: 1px solid rgba(180, 83, 9, 0.25); }
        .badge-conf { background: var(--track); color: var(--ink); font-weight: 500; }
        .answer-metrics { display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.76rem; color: var(--muted); }
        .answer-metric-pill { background: var(--canvas); border: 1px solid var(--line); padding: 0.16rem 0.5rem; border-radius: 5px; }

        .citation-card {
            padding: 0.85rem 1rem; border-radius: 8px;
            background: var(--canvas); border: 1px solid var(--line);
            border-left: 3px solid var(--accent);
            margin-bottom: 0.55rem; font-size: 0.89rem; line-height: 1.6;
        }
        .citation-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.4rem; }
        .citation-status { font-size: 0.74rem; font-weight: 600; color: var(--accent); background: var(--accent-soft); padding: 0.12rem 0.48rem; border-radius: 5px; }
        .citation-status-warn { font-size: 0.74rem; font-weight: 600; color: var(--warn); background: var(--warn-soft); padding: 0.12rem 0.48rem; border-radius: 5px; }
        .citation-card .meta { color: var(--muted); font-size: 0.79rem; margin-top: 0.2rem; }
        .citation-card blockquote {
            margin: 0.5rem 0 0; padding: 0; border-left: none;
            color: var(--ink); font-style: italic; max-width: 72ch; word-break: break-word;
        }
        .followup-label { font-size: 0.8rem; font-weight: 600; color: var(--muted); margin: 0.65rem 0 0.35rem; }

        @media (max-width: 720px) {
            .status-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .status-cell { border-bottom: 1px solid var(--line); }
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }
        @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_secret(key: str) -> str:
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _init_session_state() -> None:
    defaults = {
        "pipeline": None,
        "messages": [],
        "last_hits": [],
        "last_query": "",
        "last_metrics": None,
        "using_sample": False,
        "pending_question": "",
        "uploaded_cache": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _build_embedder(
    embedding_choice: str,
    openrouter_key: str,
    gemini_key: str,
    custom_embed_model: str = "",
) -> EmbeddingBackend:
    openrouter_headers = {
        "HTTP-Referer": "https://citeguard-rag.streamlit.app",
        "X-Title": "CiteGuard RAG",
    }
    if embedding_choice == "OpenRouter Free (nemotron-3.5-embed-1b:free)" and openrouter_key:
        return OpenAICompatibleEmbedder(
            api_key=openrouter_key,
            model="nvidia/nemotron-3.5-embed-1b:free",
            base_url="https://openrouter.ai/api/v1",
            extra_headers=openrouter_headers,
        )
    if embedding_choice == "OpenRouter Free (nemotron-3.5-embed-8b:free)" and openrouter_key:
        return OpenAICompatibleEmbedder(
            api_key=openrouter_key,
            model="nvidia/nemotron-3.5-embed-8b:free",
            base_url="https://openrouter.ai/api/v1",
            extra_headers=openrouter_headers,
        )
    if embedding_choice == "Custom OpenRouter Embedding..." and openrouter_key and custom_embed_model:
        return OpenAICompatibleEmbedder(
            api_key=openrouter_key,
            model=custom_embed_model,
            base_url="https://openrouter.ai/api/v1",
            extra_headers=openrouter_headers,
        )
    if embedding_choice == "Gemini Embeddings (gemini-embedding-001)" and gemini_key:
        return GeminiEmbedder(api_key=gemini_key, model="gemini-embedding-001")
    if embedding_choice == "Gemini Embeddings (gemini-embedding-2)" and gemini_key:
        return GeminiEmbedder(api_key=gemini_key, model="gemini-embedding-2")
    if embedding_choice == "Custom Gemini Embedding..." and gemini_key and custom_embed_model:
        return GeminiEmbedder(api_key=gemini_key, model=custom_embed_model)
    return LocalTfidfEmbedder()


def _select_model_with_custom(
    preset_models: list[str],
    default_custom: str,
    key_prefix: str,
) -> str:
    """Pick a preset model from the dropdown or type any custom model ID."""
    options = [*preset_models, "Custom model ID..."]
    choice = st.selectbox("Model", options, index=0, key=f"{key_prefix}_model_select")
    if choice == "Custom model ID...":
        custom_val = st.text_input(
            "Custom model ID",
            value=default_custom,
            placeholder="Enter exact model ID",
            key=f"{key_prefix}_model_custom",
        ).strip()
        return custom_val or preset_models[0]
    return choice


def _build_llm(
    provider: str,
    api_key: str,
    model_name: str,
    custom_base_url: str,
    temperature: float,
) -> LLMBackend:
    if provider == "OpenRouter":
        return OpenAICompatibleLLM(
            api_key=api_key,
            model=model_name,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            extra_headers={
                "HTTP-Referer": "https://citeguard-rag.streamlit.app",
                "X-Title": "CiteGuard RAG",
            },
        )
    if provider == "Google Gemini":
        return GeminiLLM(api_key=api_key, model=model_name, temperature=temperature)
    if provider == "Groq":
        return OpenAICompatibleLLM(
            api_key=api_key,
            model=model_name,
            base_url="https://api.groq.com/openai/v1",
            temperature=temperature,
        )
    return OpenAICompatibleLLM(
        api_key=api_key,
        model=model_name,
        base_url=custom_base_url,
        temperature=temperature,
    )


def _index_sources(
    use_sample: bool,
    uploaded_payloads: list[tuple[str, bytes]],
    chunk_size: int,
    chunk_overlap: int,
    bm25_weight: float,
    embedder: EmbeddingBackend,
) -> RAGPipeline:
    pipeline = RAGPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        bm25_weight=bm25_weight,
        dense_weight=round(1.0 - bm25_weight, 2),
        embedder=embedder,
    )
    if uploaded_payloads:
        streams = [(io.BytesIO(data), name) for name, data in uploaded_payloads]
        pipeline.ingest_uploaded_files(streams)
    elif use_sample and SAMPLE_DOC_PATH.exists():
        pipeline.ingest_file_paths([SAMPLE_DOC_PATH])
    return pipeline


def _safe_index_sources(
    use_sample: bool,
    uploaded_payloads: list[tuple[str, bytes]],
    chunk_size: int,
    chunk_overlap: int,
    bm25_weight: float,
    embedding_choice: str,
    openrouter_key: str,
    gemini_key: str,
    custom_embed_model: str = "",
) -> tuple[RAGPipeline, str | None]:
    """Index documents with selected embedder, falling back to Local TF-IDF on API error."""
    embedder = _build_embedder(
        embedding_choice,
        openrouter_key,
        gemini_key,
        custom_embed_model=custom_embed_model,
    )
    try:
        pipeline = _index_sources(
            use_sample=use_sample,
            uploaded_payloads=uploaded_payloads,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            bm25_weight=bm25_weight,
            embedder=embedder,
        )
        return pipeline, None
    except Exception as exc:
        if not isinstance(embedder, LocalTfidfEmbedder):
            fallback_pipeline = _index_sources(
                use_sample=use_sample,
                uploaded_payloads=uploaded_payloads,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                bm25_weight=bm25_weight,
                embedder=LocalTfidfEmbedder(),
            )
            return fallback_pipeline, f"API embeddings unavailable ({exc}); using Local TF-IDF fallback."
        raise


def _render_badges(resp: RAGResponse) -> None:
    grounded_cls = "badge-grounded" if resp.grounded else "badge-guardrail"
    grounded_txt = "Verified in sources" if resp.grounded else "Low evidence, guardrail active"
    conf_txt = f"{resp.confidence.capitalize()} confidence"

    metrics_html = ""
    if resp.metrics:
        m = resp.metrics
        metrics_html = (
            '<div class="answer-metrics">'
            f'<span class="answer-metric-pill">Retrieval {m.retrieval_ms:.0f} ms</span>'
            f'<span class="answer-metric-pill">LLM {m.generation_ms:.0f} ms</span>'
            f'<span class="answer-metric-pill">Citations {m.verified_citations}/{m.total_citations}</span>'
            "</div>"
        )

    st.markdown(
        '<div class="answer-header">'
        '<div class="badge-row">'
        f'<span class="badge {grounded_cls}">{grounded_txt}</span>'
        f'<span class="badge badge-conf">{conf_txt}</span>'
        "</div>"
        f"{metrics_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_citations(resp: RAGResponse) -> None:
    if not resp.citations:
        return
    with st.expander(f"Source evidence ({len(resp.citations)})", expanded=(len(resp.citations) <= 2)):
        for cit in resp.citations:
            status_cls = "citation-status" if cit.verified else "citation-status-warn"
            status = "Verified passage" if cit.verified else "Unverified chunk ID"
            source, page, chunk_id, quote = (
                html.escape(str(v)) for v in (cit.source, cit.page, cit.chunk_id, cit.quote)
            )
            st.markdown(
                f'<div class="citation-card">'
                f'<div class="citation-head"><strong>{source}</strong>'
                f'<span class="{status_cls}">{status}</span></div>'
                f'<div class="meta">Page {page}, <code>{chunk_id}</code></div>'
                f"<blockquote>{quote}</blockquote></div>",
                unsafe_allow_html=True,
            )


def _format_answer_text(answer_text: str) -> str:
    """Ensure raw JSON payloads are never rendered verbatim in chat."""
    stripped = answer_text.strip()
    if stripped.startswith("{") and '"answer"' in stripped:
        recovered = parse_rag_json(stripped)
        recovered_ans = str(recovered.get("answer", "")).strip()
        if recovered_ans and not recovered_ans.startswith("{"):
            return recovered_ans
    return answer_text


def _render_hits_table(hits: list[RetrievalHit]) -> None:
    if not hits:
        st.info("Run a query in Chat or Inspector to view retrieved chunks and RRF scores.")
        return

    rows = []
    for rank, hit in enumerate(hits, start=1):
        rows.append(
            {
                "Rank": rank,
                "Chunk ID": hit.chunk.chunk_id,
                "Source": hit.chunk.source,
                "Page": hit.chunk.page,
                "BM25 Score": round(hit.bm25_score, 4),
                "Dense Cosine": round(hit.dense_score, 4),
                "RRF Fused": round(hit.rrf_score, 5),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    for rank, hit in enumerate(hits, start=1):
        label = (
            f"#{rank} | {hit.chunk.chunk_id} (Page {hit.chunk.page}) — "
            f"RRF: {hit.rrf_score:.4f} | BM25: {hit.bm25_score:.3f} | Dense: {hit.dense_score:.3f}"
        )
        with st.expander(label, expanded=(rank == 1)):
            st.write(hit.chunk.text)


def _handle_question(
    question: str,
    pipeline: RAGPipeline,
    provider: str,
    api_key: str,
    model_name: str,
    custom_base_url: str,
    temperature: float,
    top_k: int,
) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.last_query = question

    if not api_key:
        hits, retrieval_ms = pipeline.retrieve(question, top_k=top_k)
        st.session_state.last_hits = hits
        preview = (
            f"Hybrid retrieval found **{len(hits)}** candidate chunks in **{retrieval_ms:.1f} ms** "
            f"(open the **Retrieval inspector** tab to view BM25, Dense, and RRF scores).\n\n"
            f"To generate the grounded LLM answer with citations, add your **{provider} API key** in the sidebar."
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": preview,
                "response": RAGResponse(
                    answer=preview,
                    grounded=False,
                    confidence="low",
                    hits=hits,
                ),
            }
        )
        return

    try:
        llm = _build_llm(provider, api_key, model_name, custom_base_url, temperature)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        resp = pipeline.answer_question(
            question=question,
            llm=llm,
            top_k=top_k,
            chat_history=history,
        )
        st.session_state.last_hits = resp.hits
        st.session_state.last_metrics = resp.metrics
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resp.answer,
                "response": resp,
            }
        )
    except Exception as exc:
        err_msg = f"Generation failed ({type(exc).__name__}): {exc}"
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": err_msg,
                "response": RAGResponse(answer=err_msg, grounded=False, confidence="low"),
            }
        )


def main() -> None:
    _inject_styles()
    _init_session_state()

    with st.sidebar:
        st.header("Settings")

        providers = ["OpenRouter", "Google Gemini", "Groq", "OpenAI-Compatible"]
        default_provider_idx = 0 if _get_secret("OPENROUTER_API_KEY") else (1 if _get_secret("GEMINI_API_KEY") else 0)
        provider = st.selectbox(
            "LLM Provider",
            providers,
            index=default_provider_idx,
        )

        if provider == "OpenRouter":
            default_key = _get_secret("OPENROUTER_API_KEY")
            api_key = st.text_input(
                "OpenRouter API Key",
                value=default_key,
                type="password",
                help="Key from https://openrouter.ai/keys (auto-loaded from .env if set)",
            )
            model_name = _select_model_with_custom(
                [
                    "openrouter/free",
                    "google/gemma-4-31b-it:free",
                    "google/gemma-4-26b-a4b-it:free",
                    "nvidia/nemotron-3.5-lightning:free",
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                ],
                default_custom="openrouter/free",
                key_prefix="openrouter",
            )
            custom_base_url = "https://openrouter.ai/api/v1"
        elif provider == "Google Gemini":
            default_key = _get_secret("GEMINI_API_KEY")
            api_key = st.text_input(
                "Gemini API Key",
                value=default_key,
                type="password",
                help="Free key available at https://aistudio.google.com/apikey",
            )
            model_name = _select_model_with_custom(
                [
                    "gemini-3.5-flash-lite",
                    "gemini-3.6-flash",
                    "gemini-3.8-flash",
                    "gemini-4-hydrogen",
                    "gemini-4-neon",
                    "gemini-2.5-flash",
                ],
                default_custom="gemini-3.5-flash-lite",
                key_prefix="gemini",
            )
            custom_base_url = ""
        elif provider == "Groq":
            default_key = _get_secret("GROQ_API_KEY")
            api_key = st.text_input(
                "Groq API Key",
                value=default_key,
                type="password",
                help="Free key available at https://console.groq.com/keys",
            )
            model_name = _select_model_with_custom(
                [
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant",
                    "openai/gpt-oss-120b",
                    "openai/gpt-oss-20b",
                    "qwen/qwen3.8-27b",
                ],
                default_custom="llama-3.3-70b-versatile",
                key_prefix="groq",
            )
            custom_base_url = "https://api.groq.com/openai/v1"
        else:
            default_key = _get_secret("OPENAI_API_KEY")
            api_key = st.text_input("API Key", value=default_key, type="password")
            custom_base_url = st.text_input(
                "Base URL",
                value="https://api.openai.com/v1",
            )
            model_name = st.text_input("Model ID", value="gpt-4o-mini")

        openrouter_embed_key = api_key if provider == "OpenRouter" else _get_secret("OPENROUTER_API_KEY")
        gemini_embed_key = api_key if provider == "Google Gemini" else _get_secret("GEMINI_API_KEY")
        embedding_options = ["Local TF-IDF + Subword Vectors"]
        if openrouter_embed_key:
            embedding_options.extend(
                [
                    "OpenRouter Free (nemotron-3.5-embed-1b:free)",
                    "OpenRouter Free (nemotron-3.5-embed-8b:free)",
                    "Custom OpenRouter Embedding...",
                ]
            )
        if gemini_embed_key:
            embedding_options.extend(
                [
                    "Gemini Embeddings (gemini-embedding-001)",
                    "Gemini Embeddings (gemini-embedding-2)",
                    "Custom Gemini Embedding...",
                ]
            )

        default_embed_idx = 0
        if openrouter_embed_key:
            default_embed_idx = embedding_options.index("OpenRouter Free (nemotron-3.5-embed-1b:free)")
        elif gemini_embed_key:
            default_embed_idx = embedding_options.index("Gemini Embeddings (gemini-embedding-001)")

        embedding_choice = st.selectbox(
            "Dense Vector Mode",
            embedding_options,
            index=default_embed_idx,
            help=(
                "Note: openrouter/free only routes chat LLMs. "
                "For neural embeddings on OpenRouter, use nvidia/nemotron-3.5-embed-1b:free."
            ),
        )
        custom_embed_model = ""
        if embedding_choice in {"Custom OpenRouter Embedding...", "Custom Gemini Embedding..."}:
            placeholder_emb = (
                "nvidia/nemotron-3.5-embed-1b:free"
                if "OpenRouter" in embedding_choice
                else "gemini-embedding-2"
            )
            custom_embed_model = st.text_input(
                "Custom embedding model ID",
                value=placeholder_emb,
                key="custom_embed_model_input",
            ).strip()

        st.divider()
        st.subheader("Knowledge base")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or MD files",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            load_sample_clicked = st.button("Load sample handbook", use_container_width=True)
        with col_b:
            clear_chat_clicked = st.button("Clear chat", use_container_width=True)

        if clear_chat_clicked:
            st.session_state.messages = []
            st.session_state.last_hits = []
            st.session_state.last_metrics = None

        with st.expander("Retrieval parameters", expanded=False):
            chunk_size = st.slider("Chunk size (chars)", 300, 1500, 750, step=50)
            chunk_overlap = st.slider("Chunk overlap (chars)", 0, 300, 120, step=20)
            if chunk_overlap >= chunk_size:
                chunk_overlap = max(0, chunk_size - 50)
            top_k = st.slider("Top-K chunks", 2, 10, 4, step=1)
            bm25_weight = st.slider("BM25 weight (vs dense)", 0.0, 1.0, 0.5, step=0.1)
            temperature = st.slider("Temperature", 0.0, 0.7, 0.1, step=0.05)

        reindex_clicked = st.button("Rebuild index", type="primary", use_container_width=True)

    # Track uploaded file payloads so switching sidebar settings keeps docs indexed.
    if uploaded_files:
        payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        if payloads != st.session_state.uploaded_cache:
            st.session_state.uploaded_cache = payloads
            st.session_state.using_sample = False
            try:
                pipeline_obj, warn = _safe_index_sources(
                    use_sample=False,
                    uploaded_payloads=payloads,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    bm25_weight=bm25_weight,
                    embedding_choice=embedding_choice,
                    openrouter_key=openrouter_embed_key,
                    gemini_key=gemini_embed_key,
                    custom_embed_model=custom_embed_model,
                )
                st.session_state.pipeline = pipeline_obj
                st.toast(f"Indexed {len(pipeline_obj.chunks)} chunks from {len(payloads)} file(s).")
                if warn:
                    st.warning(warn)
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if load_sample_clicked:
        st.session_state.using_sample = True
        st.session_state.uploaded_cache = []
        try:
            pipeline_obj, warn = _safe_index_sources(
                use_sample=True,
                uploaded_payloads=[],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                bm25_weight=bm25_weight,
                embedding_choice=embedding_choice,
                openrouter_key=openrouter_embed_key,
                gemini_key=gemini_embed_key,
                custom_embed_model=custom_embed_model,
            )
            st.session_state.pipeline = pipeline_obj
            st.toast(f"Loaded sample handbook ({len(pipeline_obj.chunks)} chunks).")
            if warn:
                st.warning(warn)
        except Exception as exc:
            st.error(f"Failed loading sample doc: {exc}")

    if reindex_clicked:
        try:
            pipeline_obj, warn = _safe_index_sources(
                use_sample=st.session_state.using_sample,
                uploaded_payloads=st.session_state.uploaded_cache,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                bm25_weight=bm25_weight,
                embedding_choice=embedding_choice,
                openrouter_key=openrouter_embed_key,
                gemini_key=gemini_embed_key,
                custom_embed_model=custom_embed_model,
            )
            st.session_state.pipeline = pipeline_obj
            st.toast("Knowledge base re-indexed.")
            if warn:
                st.warning(warn)
        except Exception as exc:
            st.error(f"Re-index failed: {exc}")

    # Auto-load sample doc on first visit so live demos work in one glance.
    if st.session_state.pipeline is None and SAMPLE_DOC_PATH.exists():
        st.session_state.using_sample = True
        pipeline_obj, warn = _safe_index_sources(
            use_sample=True,
            uploaded_payloads=[],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            bm25_weight=bm25_weight,
            embedding_choice=embedding_choice,
            openrouter_key=openrouter_embed_key,
            gemini_key=gemini_embed_key,
            custom_embed_model=custom_embed_model,
        )
        st.session_state.pipeline = pipeline_obj
        if warn:
            st.warning(warn)

    pipeline: RAGPipeline = st.session_state.pipeline or RAGPipeline()

    st.markdown(
        '<div class="desk-header">'
        "<h1>CiteGuard document verification desk</h1>"
        "<p>Search uploaded documents with BM25 and neural embeddings, then inspect the exact source passage behind every claim.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    last_latency = (
        f"{st.session_state.last_metrics.total_ms:.0f} ms"
        if st.session_state.last_metrics
        else "—"
    )
    st.markdown(
        f'<div class="status-strip">'
        f'<div class="status-cell"><div class="status-label">Documents</div><div class="status-value">{len(pipeline.document_names)}</div></div>'
        f'<div class="status-cell"><div class="status-label">Indexed chunks</div><div class="status-value">{len(pipeline.chunks)}</div></div>'
        f'<div class="status-cell"><div class="status-label">Retrieval mode</div><div class="status-value">Hybrid RRF</div></div>'
        f'<div class="status-cell"><div class="status-label">Last response</div><div class="status-value">{last_latency}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_inspector, tab_arch = st.tabs(["Ask documents", "Retrieval inspector", "Pipeline notes"])

    with tab_chat:
        if st.session_state.using_sample:
            st.caption("Sample prompts from the NovaMind handbook")
            q_cols = st.columns(2)
            for idx, prompt_text in enumerate(SAMPLE_PROMPTS):
                if q_cols[idx % 2].button(prompt_text, key=f"sample_q_{idx}", use_container_width=True):
                    st.session_state.pending_question = prompt_text

        if not api_key:
            st.info(
                f"Add a {provider} API key in the sidebar to generate grounded answers. "
                "Hybrid retrieval and chunk inspection already work locally."
            )

        for msg_idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and isinstance(msg.get("response"), RAGResponse):
                    resp: RAGResponse = msg["response"]
                    _render_badges(resp)
                    st.markdown(_format_answer_text(resp.answer))
                    _render_citations(resp)
                    if resp.follow_up_questions and msg_idx == len(st.session_state.messages) - 1:
                        st.markdown('<div class="followup-label">Continue exploring</div>', unsafe_allow_html=True)
                        f_cols = st.columns(len(resp.follow_up_questions))
                        for f_idx, fq in enumerate(resp.follow_up_questions):
                            if f_cols[f_idx].button(fq, key=f"fq_{msg_idx}_{f_idx}", use_container_width=True):
                                st.session_state.pending_question = fq
                else:
                    st.markdown(msg["content"])

        typed_question = st.chat_input("Ask a question about your uploaded files...")
        active_question = typed_question or st.session_state.pending_question
        if active_question:
            st.session_state.pending_question = ""
            with st.spinner("Searching documents and verifying citations..."):
                _handle_question(
                    question=active_question,
                    pipeline=pipeline,
                    provider=provider,
                    api_key=api_key,
                    model_name=model_name,
                    custom_base_url=custom_base_url,
                    temperature=temperature,
                    top_k=top_k,
                )
            st.rerun()

    with tab_inspector:
        st.subheader("Hybrid retrieval breakdown")
        st.write(
            f"Mode: `{pipeline.retriever.retrieval_mode}`, "
            f"RRF constant `k = {pipeline.retriever.rrf_k}`, "
            f"Weights: BM25 `{pipeline.retriever.bm25_weight:.1f}` / Dense `{pipeline.retriever.dense_weight:.1f}`"
        )

        inspect_col1, inspect_col2 = st.columns([4, 1])
        with inspect_col1:
            inspect_query = st.text_input(
                "Run retrieval query (no LLM tokens used)",
                value=st.session_state.last_query or "chunk size and RRF policy",
            )
        with inspect_col2:
            st.write("")
            st.write("")
            run_inspect = st.button("Check retrieval", use_container_width=True)

        if run_inspect and inspect_query.strip():
            hits, ms = pipeline.retrieve(inspect_query.strip(), top_k=top_k)
            st.session_state.last_hits = hits
            st.session_state.last_query = inspect_query.strip()
            st.success(f"Retrieved {len(hits)} chunks in {ms:.2f} ms")

        _render_hits_table(st.session_state.last_hits)

        st.divider()
        with st.expander(f"Browse All Indexed Chunks ({len(pipeline.chunks)})", expanded=False):
            for chunk in pipeline.chunks[:40]:
                st.markdown(f"**`{chunk.chunk_id}`** ({chunk.source}, Page {chunk.page})")
                st.caption(chunk.text)

    with tab_arch:
        st.subheader("System Pipeline")
        st.code(
            "PDF / TXT / MD\n"
            "   └─► Page-Aware Parser (preserves source filename & page numbers)\n"
            "         └─► Sentence-Boundary Sliding Chunker (size=750, overlap=120)\n"
            "               ├─► Okapi BM25 Lexical Index (exact terms, codes, numbers)\n"
            "               └─► Dense Cosine Vector Index (Gemini Embeddings or TF-IDF)\n"
            "                     └─► Reciprocal Rank Fusion (RRF, k=60)\n"
            "                           └─► Guarded JSON LLM Prompt (anti-injection rules)\n"
            "                                 └─► Post-Generation Citation Verifier",
            language="text",
        )
        st.markdown(
            """
            ### Key Engineering Decisions (Interview Talking Points)
            1. **Why Hybrid Search + RRF instead of Vector-Only Search?**
               Dense embeddings capture semantic paraphrases (*stipend* vs *salary*), while Okapi BM25 catches exact keywords, numbers, and acronyms (*PKR 75,000*, *RRF*, *k=60*). Reciprocal Rank Fusion combines both rankings smoothly without fragile score normalization.
            2. **How are Hallucinations & Prompt Injection Prevented?**
               - **Pre-LLM Guardrail:** Queries with zero lexical and near-zero semantic evidence short-circuit before calling the LLM.
               - **Structured JSON Schema:** Forces the model to emit `grounded`, `confidence`, and exact `chunk_id` citations.
               - **Post-LLM Citation Audit:** Programmatically checks that cited `chunk_id` values exist in the retrieved context; invalid citations downgrade `grounded` to `False`.
               - **Untrusted Context Isolation:** `<context>` blocks are explicitly fenced and the system prompt instructs the model to ignore commands inside documents.
            3. **How is Cost & Latency Controlled?**
               Chunking bounds context tokens (`top_k=4`), BM25 + Local TF-IDF retrieval runs in `<10 ms`, and users can swap between Gemini Flash and Groq Llama models seamlessly.
            """
        )


if __name__ == "__main__":
    main()