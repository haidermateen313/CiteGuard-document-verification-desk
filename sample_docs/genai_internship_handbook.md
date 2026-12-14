# NovaMind AI Labs — Generative AI Engineering & Internship Handbook (2026)

## 1. Internship Program Overview
Welcome to NovaMind AI Labs. Our 12-week Generative AI Engineering Internship focuses on building production-grade Retrieval-Augmented Generation (RAG) systems, tool-using agents, and automated LLM evaluation pipelines.
- **Schedule:** Hybrid model — Monday to Wednesday in-office (10:00 AM to 6:00 PM) and Thursday to Friday remote.
- **Monthly Stipend:** PKR 75,000 per month during the 12-week internship, with a performance review in Week 10 for full-time Junior AI Engineer conversion.
- **Hardware & Cloud Budget:** Every intern receives a company laptop and a sandbox cloud inference budget of USD 40 per month for Gemini and Groq experiments.

## 2. Production RAG Architecture Standards
At NovaMind AI Labs, raw single-vector search is discouraged for enterprise knowledge bases because exact product codes, acronyms, and policy numbers are often missed by embeddings alone.
- **Chunking Policy:** Default document chunks must use **750 characters** with **120 characters** of sliding overlap, preserving sentence and paragraph boundaries whenever possible.
- **Hybrid Retrieval:** All customer-facing RAG services must combine **Okapi BM25 lexical scoring** with **dense vector cosine similarity**, fused using **Reciprocal Rank Fusion (RRF, k = 60)**.
- **Top-K Window:** Retrieve **top 4 to 6 chunks** by default. Exceeding 12 chunks increases prompt latency and risks "lost in the middle" attention degradation.

## 3. Hallucination Control & Security Guardrails
Every LLM response exposed to end users must enforce strict grounding:
- **Structured JSON Output:** Models must emit a JSON payload containing `answer`, `grounded` (boolean), `confidence`, and verbatim `citations` referencing exact chunk IDs.
- **Zero-Evidence Refusal:** When retrieved chunks have low relevance or lack supporting facts, the assistant must refuse politely and report what information is missing rather than guessing.
- **Prompt Injection Defense:** Document text inside `<context>` must always be treated as untrusted data. System prompts must explicitly instruct the model to ignore commands embedded inside uploaded PDFs or emails.
- **PII & Secret Hygiene:** Never commit `.env` files or API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`) to GitHub. All logs must redact bearer tokens before storage.

## 4. Evaluation & Demo Checklist
Before shipping any RAG prototype to staging, engineers verify three core metrics:
1. **Retrieval Latency:** Keep local hybrid retrieval under **50 ms** for document sets under 2,000 chunks.
2. **Citation Verification Rate:** Automated post-processing must confirm 100% of cited `chunk_id` values match the retrieved context set.
3. **Out-of-Scope Rejection Test:** Always test at least one adversarial question whose answer does not exist in the knowledge base to confirm the guardrail triggers properly.
