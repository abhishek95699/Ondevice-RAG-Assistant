import requests
from src.metrics import TelemetryTimer

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """You are an on-device syllabus assistant.
Answer ONLY using the provided context chunks.
Rules:
1. Cite exact page numbers like [p. 12] for every factual claim.
2. If the answer is not explicitly in the context, reply exactly: INSUFFICIENT_CONTEXT
3. Never guess or use outside knowledge."""


def embed_texts(texts: list[str], timeout: int = 120) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=timeout,
        )
        resp.raise_for_status()
        vectors.append(resp.json()["embedding"])
    return vectors


def generate_grounded_answer(
    question: str,
    contexts: list[dict],
    is_cold: bool = False,
    timeout: int = 180,
) -> tuple[str, dict]:
    formatted_ctx = "\n\n".join(
        f"[Chunk {c['chunk_id']} | Page {c['page_num']}]: {c['text']}"
        for c in contexts
    )
    user_prompt = f"Context:\n{formatted_ctx}\n\nQuestion: {question}\n\nAnswer:"

    payload = {
        "model": CHAT_MODEL,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_gpu": 0,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    timer = TelemetryTimer(is_cold=is_cold)
    with timer:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
        timer.tick()

    answer = resp.json()["message"]["content"].strip()
    telemetry = timer.to_telemetry()
    return answer, {
        "latency_sec": telemetry.elapsed_sec,
        "rss_peak_mb": telemetry.rss_peak_mb,
        "is_cold": telemetry.is_cold,
    }
