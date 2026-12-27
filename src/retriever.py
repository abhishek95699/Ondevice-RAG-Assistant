import json
import pickle
import re
from pathlib import Path
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from src.llm import embed_texts


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def load_chunks(chunks_path: Path) -> list[dict]:
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_indexes(
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    index_path: Path = Path("data/processed/faiss.index"),
    bm25_path: Path = Path("data/processed/bm25_corpus.pkl"),
) -> tuple[faiss.Index, BM25Okapi, list[dict]]:
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]

    emb = np.array(embed_texts(texts), dtype="float32")
    faiss.normalize_L2(emb)

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    with bm25_path.open("wb") as f:
        pickle.dump({"tokens": tokenized, "chunks": chunks}, f)

    return index, bm25, chunks


def load_indexes(
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    index_path: Path = Path("data/processed/faiss.index"),
    bm25_path: Path = Path("data/processed/bm25_corpus.pkl"),
) -> tuple[faiss.Index, BM25Okapi, list[dict]]:
    if not index_path.exists() or not bm25_path.exists():
        return build_indexes(chunks_path, index_path, bm25_path)

    chunks = load_chunks(chunks_path)
    index = faiss.read_index(str(index_path))
    with bm25_path.open("rb") as f:
        data = pickle.load(f)
    return index, BM25Okapi(data["tokens"]), chunks


def rrf_fuse(rankings: list[list[int]], k: int = 60, top_k: int = 5) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranked_ids in rankings:
        for rank, doc_idx in enumerate(ranked_ids, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


def retrieve(
    query: str,
    mode: str = "hybrid_rrf",
    top_k: int = 5,
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    index_path: Path = Path("data/processed/faiss.index"),
    bm25_path: Path = Path("data/processed/bm25_corpus.pkl"),
) -> list[dict]:
    index, bm25, chunks = load_indexes(chunks_path, index_path, bm25_path)

    q_vec = np.array(embed_texts([query]), dtype="float32")
    faiss.normalize_L2(q_vec)
    dense_scores, dense_ids = index.search(q_vec, min(top_k * 2, len(chunks)))
    dense_ranking = [int(i) for i in dense_ids[0] if i != -1]

    if mode == "dense":
        selected = [(idx, float(dense_scores[0][rank])) for rank, idx in enumerate(dense_ranking[:top_k])]
    elif mode == "hybrid_rrf":
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_ranking = list(np.argsort(bm25_scores)[::-1][: top_k * 2])
        selected = rrf_fuse([dense_ranking, bm25_ranking], k=60, top_k=top_k)
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    results: list[dict] = []
    for idx, score in selected:
        item = dict(chunks[idx])
        item["score"] = round(float(score), 4)
        results.append(item)
    return results
