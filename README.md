# CiteGuard RAG — Grounded Hybrid-Search Document Assistant

**CiteGuard RAG** is a production-style Retrieval-Augmented Generation (RAG) web application designed to eliminate hallucinations, prevent prompt injection, and make retrieval completely explainable.

## Key Engineering Highlights
- **Transparent Hybrid Retrieval (No Black-Box Wrapper):** Combines **Okapi BM25** lexical scoring (for exact terms, numbers, and codes) with **Dense Cosine Similarity** (Google Gemini Embeddings or pure-Python TF-IDF + character-trigram vectors) fused via **Reciprocal Rank Fusion (RRF, k = 60)**.
- **Anti-Hallucination Guardrails:**
  - **Pre-LLM Evidence Floor:** Short-circuits out-of-scope queries with zero supporting evidence before calling an LLM.
  - **Structured JSON Generation:** Enforces `answer`, `grounded`, `confidence`, verbatim `citations`, and `follow_up_questions`.
  - **Post-LLM Citation Verification:** Programmatically verifies that every cited `chunk_id` exists in the retrieved top-K context set.
- **Prompt Injection Defense:** Document chunks are isolated inside `<context>` delimiters with explicit untrusted-data system instructions.
- **Retrieval Explainability Inspector:** View exact `BM25 Score`, `Dense Cosine`, and `RRF Fused` scores per chunk without spending LLM tokens.
- **Multi-Provider Support:** Works seamlessly with **OpenRouter** (`openrouter/free` / Gemma / Nemotron), **Google Gemini** (`google-genai`), **Groq** (`llama-3.3-70b-versatile`), or any **OpenAI-compatible** endpoint.

## Architecture

```text
PDF / TXT / MD
   └─► Page-Aware Parser (source filename & page numbers)
         └─► Sentence-Boundary Sliding Chunker (size=750, overlap=120)
               ├─► Okapi BM25 Lexical Index
               └─► Dense Vector Index (Gemini Embeddings or Local TF-IDF)
                     └─► Reciprocal Rank Fusion (RRF, k=60)
                           └─► Guarded JSON LLM Prompt
                                 └─► Post-Generation Citation Verifier
```

## Quick Start (Local)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Add OPENROUTER_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY in .env (or paste directly in the UI sidebar)
streamlit run app.py
```

Run automated tests:

```bash
pytest -v
```

## Free 2-Minute Live Deployment (Streamlit Community Cloud)
1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, and select `app.py`.
3. Optionally add `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY` in **App Settings -> Secrets** (or enter keys directly in the sidebar during your live demo).
4. Click **Deploy** and share your live URL!
