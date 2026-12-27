import argparse
import csv
import json
from pathlib import Path
import pandas as pd
from src.llm import generate_grounded_answer
from src.retriever import retrieve
from src.verify import verify_answer


def load_questions(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def page_hit(expected_page: str, retrieved_pages: list[int], cited_pages: list[int]) -> bool:
    expected_page = (expected_page or "").strip()
    if not expected_page:
        return False
    try:
        exp = int(float(expected_page))
    except ValueError:
        return False
    return (exp in cited_pages) or (exp in retrieved_pages)


def run_eval(mode: str, questions_path: Path, out_path: Path, top_k: int = 5) -> pd.DataFrame:
    rows = load_questions(questions_path)
    results: list[dict] = []

    for idx, q in enumerate(rows):
        is_cold = idx == 0
        question = q.get("question", "")
        expected_answerable = str(q["expected_answerable"]).strip().lower() in {"true", "1", "yes"}

        contexts = retrieve(question, mode=mode, top_k=top_k)
        answer, telemetry = generate_grounded_answer(question, contexts, is_cold=is_cold)
        ver = verify_answer(answer, contexts)

        if expected_answerable:
            task_correct = (not ver["abstained"]) and ver["grounded"]
        else:
            task_correct = ver["abstained"]

        p_hit = False if not expected_answerable else page_hit(
            q.get("expected_page", ""),
            ver["retrieved_pages"],
            ver["cited_pages"],
        )

        results.append({
            "id": q.get("id") or f"q{idx+1:02d}",
            "difficulty": q.get("difficulty", "unknown"),
            "expected_answerable": expected_answerable,
            "mode": mode,
            "abstained": ver["abstained"],
            "grounded": ver["grounded"],
            "page_hit": p_hit,
            "task_correct": task_correct,
            "overlap_ratio": ver["overlap_ratio"],
            "verify_reason": ver["reason"],
            "cited_pages": json.dumps(ver["cited_pages"]),
            "retrieved_pages": json.dumps(ver["retrieved_pages"]),
            "latency_sec": telemetry["latency_sec"],
            "rss_peak_mb": telemetry["rss_peak_mb"],
            "is_cold": telemetry["is_cold"],
            "answer": answer[:400],
        })

    df = pd.DataFrame(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def summarize_ablation(dense_csv: Path, hybrid_csv: Path, out_csv: Path) -> pd.DataFrame:
    d_df = pd.read_csv(dense_csv)
    h_df = pd.read_csv(hybrid_csv)

    def stats(df: pd.DataFrame, label: str) -> dict:
        unans = df[df["expected_answerable"] == False]
        ans = df[df["expected_answerable"] == True]
        warm = df[df["is_cold"] == False]
        cold = df[df["is_cold"] == True]
        return {
            "mode": label,
            "task_accuracy": round(df["task_correct"].mean(), 3),
            "answerable_grounded_rate": round(ans["grounded"].mean(), 3) if len(ans) else 0.0,
            "refusal_accuracy": round(unans["abstained"].mean(), 3) if len(unans) else 0.0,
            "page_hit_rate": round(ans["page_hit"].mean(), 3) if len(ans) else 0.0,
            "cold_latency_sec": round(cold["latency_sec"].mean(), 3) if len(cold) else 0.0,
            "warm_latency_p50_sec": round(warm["latency_sec"].median(), 3) if len(warm) else 0.0,
            "peak_rss_mb": round(df["rss_peak_mb"].max(), 2),
        }

    summary = pd.DataFrame([
        stats(d_df, "dense"),
        stats(h_df, "hybrid_rrf"),
    ])
    summary.to_csv(out_csv, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dense", "hybrid_rrf"], required=True)
    parser.add_argument("--questions", default="data/eval/questions_25.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare-dense", default="")
    parser.add_argument("--compare-hybrid", default="")
    parser.add_argument("--summary-out", default="data/eval/ablation_summary.csv")
    args = parser.parse_args()

    df = run_eval(args.mode, Path(args.questions), Path(args.out), top_k=args.top_k)
    print(f"[{args.mode}] accuracy={df['task_correct'].mean():.3f} | saved={args.out}")

    if args.compare_dense and args.compare_hybrid:
        summary = summarize_ablation(Path(args.compare_dense), Path(args.compare_hybrid), Path(args.summary_out))
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

