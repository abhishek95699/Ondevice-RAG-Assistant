import argparse
import json
import re
from pathlib import Path
import fitz


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(pdf_path: Path, chunk_size: int = 900, overlap: int = 150) -> list[dict]:
    doc = fitz.open(pdf_path)
    chunks: list[dict] = []
    chunk_idx = 0

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        raw = clean_text(doc[page_idx].get_text("text"))
        if not raw:
            continue

        start = 0
        n = len(raw)
        while start < n:
            end = min(start + chunk_size, n)
            piece = raw[start:end].strip()
            if piece:
                chunks.append({
                    "chunk_id": f"p{page_num}_c{chunk_idx}",
                    "page_num": page_num,
                    "char_start": start,
                    "char_end": end,
                    "text": piece,
                })
                chunk_idx += 1
            if end >= n:
                break
            start = max(end - overlap, start + 1)

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default="data/raw/syllabus.pdf")
    parser.add_argument("--out", default="data/processed/chunks.jsonl")
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = chunk_pages(pdf_path, args.chunk_size, args.overlap)
    with out_path.open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Pages: {len(fitz.open(pdf_path))} | Chunks: {len(chunks)} | Saved: {out_path}")


if __name__ == "__main__":
    main()
