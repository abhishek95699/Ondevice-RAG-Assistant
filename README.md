# On-Device Syllabus RAG Assistant

100% local, CPU-only RAG pipeline for AICTE B.Tech AI & Data Science syllabus queries with hybrid retrieval (FAISS + BM25 Reciprocal Rank Fusion), deterministic citation/abstention verification, latency/RSS telemetry (`psutil`), and a Streamlit UI.

## Stack & Guardrails
- **Models (Ollama, CPU-only, `num_gpu: 0`):** `qwen2.5:3b` (chat), `nomic-embed-text` (768-d embeddings)
- **Retrieval:** FAISS (`IndexFlatIP` with L2 normalization) + `rank-bm25` fused via RRF (`k=60`)
- **Verification (`src/verify.py`):** Explicit `INSUFFICIENT_CONTEXT` abstention, page-citation matching against retrieved chunks, and lexical overlap checks
- **UI & Tests:** `app.py` (Streamlit), `tests/test_smoke.py` (`pytest`)

## Quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m pytest -q
streamlit run app.py --server.headless false --browser.gatherUsageStats false

