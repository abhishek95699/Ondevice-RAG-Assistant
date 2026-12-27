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
```

## Ablation Study (25 Questions: 10 Easy, 10 Hard, 5 Unanswerable)

| Mode | Task Accuracy | Answerable Grounded Rate | Refusal Accuracy | Page Hit Rate | Cold Latency (s) | Warm Latency p50 (s) | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.240 | 0.30 | 1.00 | 0.10 | 5.595 | 22.924 | 112.24 |
| `hybrid_rrf` | **0.280** | **0.40** | 1.00 | 0.10 | **4.423** | **20.634** | **110.31** |

## Failure Analysis & Repro
Run `bash repro/run_failures.sh` (Git Bash/WSL) or inspect `data/eval/run_hybrid.csv`:
- **Zero hallucinations on unanswerable queries:** `refusal_accuracy` = `1.00` (5/5 abstained).
- **Primary failure mode:** `missing_page_citation` (12/25 rows in `hybrid_rrf`), indicating prompt/citation formatting is the highest-leverage next iteration.
### Three Worst Failures & Next Fixes
1. **Missing Page Citations (`missing_page_citation`, 12/25 rows in `hybrid_rrf`: `q01, q03, q04, q06, q07, q09, q12, q14, q15, q16, q19, q20`):** The model answered using retrieved context but omitted the required page citation tag, which dragged down `page_hit_rate` (`0.10`).
   - *Next fix:* Add a deterministic post-generation citation formatter/regex check that appends `[Page X]` from the top-ranked retrieved chunk metadata, or run a single citation-only retry prompt.
2. **Low Task Accuracy on Hard Multi-Hop Queries (`0.280` in `hybrid_rrf`, `0.240` in `dense`):** Complex syllabus questions spanning adjacent sections scored poorly under small-context retrieval.
   - *Next fix:* Increase chunk overlap, tune RRF `k` / top-`k` candidate pool, and add a lightweight cross-encoder reranker before passing context to `qwen2.5:3b`.
3. **High CPU Warm Latency (`20.634s` p50 in `hybrid_rrf`):** Local 3B inference on CPU-only (`num_gpu: 0`) creates noticeable wait times during interactive demos.
   - *Next fix:* Cap `num_predict` for concise answers, stream tokens to the Streamlit UI so time-to-first-token feels instant, and cache repeated embeddings/queries.
