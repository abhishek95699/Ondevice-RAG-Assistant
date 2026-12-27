import re


def extract_cited_pages(answer: str) -> list[int]:
    matches = re.findall(r"(?:\bp\.?\s*|page\s*)(\d+)", answer, flags=re.IGNORECASE)
    pages: list[int] = []
    for m in matches:
        p = int(m)
        if p not in pages:
            pages.append(p)
    return pages


def token_overlap_ratio(answer: str, contexts: list[dict]) -> float:
    ans_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", answer.lower())}
    if not ans_tokens:
        return 0.0
    ctx_text = " ".join(c.get("text", "") for c in contexts).lower()
    ctx_tokens = set(re.findall(r"[a-z0-9]{3,}", ctx_text))
    return round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 3)


def verify_answer(answer: str, contexts: list[dict], min_overlap: float = 0.25) -> dict:
    abstained = "INSUFFICIENT_CONTEXT" in answer.upper()
    retrieved_pages = {int(c["page_num"]) for c in contexts}
    cited_pages = extract_cited_pages(answer)
    overlap = token_overlap_ratio(answer, contexts)

    if abstained:
        return {
            "abstained": True,
            "grounded": True,
            "cited_pages": cited_pages,
            "retrieved_pages": sorted(retrieved_pages),
            "page_match": True,
            "overlap_ratio": overlap,
            "reason": "abstained_cleanly",
        }

    page_match = bool(cited_pages) and all(p in retrieved_pages for p in cited_pages)
    grounded = page_match and (overlap >= min_overlap)

    if not cited_pages:
        reason = "missing_page_citation"
    elif not page_match:
        reason = "cited_page_not_in_retrieved"
    elif overlap < min_overlap:
        reason = "low_lexical_overlap"
    else:
        reason = "verified"

    return {
        "abstained": False,
        "grounded": grounded,
        "cited_pages": cited_pages,
        "retrieved_pages": sorted(retrieved_pages),
        "page_match": page_match,
        "overlap_ratio": overlap,
        "reason": reason,
    }
