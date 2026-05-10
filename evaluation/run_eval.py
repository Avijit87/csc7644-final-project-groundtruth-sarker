"""Run GroundTruth evaluation over a question set.

This version is compatible with the Ollama-enabled generator. It preserves the
same CLI as the earlier script while recording which backend was effectively
used.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.generator import baseline_answer, local_answer, openai_answer, should_abstain
from app.retriever import load_index, retrieve


def read_questions(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compute_recall_hit(row: Dict[str, str], retrieved: List[Dict[str, object]]) -> int:
    expected_doc = (row.get("expected_doc") or "").strip().lower()
    expected_page = (row.get("expected_page") or "").strip()

    if not expected_doc:
        return -1

    for item in retrieved:
        doc_match = expected_doc == str(item.get("source", "")).strip().lower()
        if not doc_match:
            continue
        if expected_page:
            if str(item.get("page", "")).strip() == expected_page:
                return 1
        else:
            return 1
    return 0


def infer_backend(mode: str) -> str:
    if mode == "rag_local":
        return "local_extract"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return f"ollama:{os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')}"


def run_one_question(
    index_path: Path,
    question_row: Dict[str, str],
    mode: str,
    top_k: int,
    model: str,
) -> Dict[str, object]:
    question = question_row["question"]
    record: Dict[str, object] = {
        "question": question,
        "module": question_row.get("module", ""),
        "topic": question_row.get("topic", ""),
        "mode": mode,
        "backend": infer_backend(mode),
        "expected_doc": question_row.get("expected_doc", ""),
        "expected_page": question_row.get("expected_page", ""),
    }

    if mode == "baseline":
        start = time.perf_counter()
        answer = baseline_answer(question, model=model)
        latency = time.perf_counter() - start
        record.update(
            {
                "top1_doc": "",
                "top1_page": "",
                "top2_doc": "",
                "top2_page": "",
                "top3_doc": "",
                "top3_page": "",
                "top1_score": "",
                "top2_score": "",
                "top3_score": "",
                "recall_hit": "",
                "abstained": "",
                "answer": answer,
                "latency_sec": f"{latency:.4f}",
                "groundedness_manual_1to5": "",
                "accuracy_manual": "",
                "notes": "",
            }
        )
        return record

    index_obj = load_index(index_path)
    start = time.perf_counter()
    retrieved = retrieve(index_obj, question, top_k=top_k)
    answer = openai_answer(question, retrieved, model=model) if mode == "rag_synth" else local_answer(question, retrieved)
    latency = time.perf_counter() - start

    padded = list(retrieved) + [{}] * max(0, 3 - len(retrieved))
    record.update(
        {
            "top1_doc": padded[0].get("source", ""),
            "top1_page": padded[0].get("page", ""),
            "top2_doc": padded[1].get("source", ""),
            "top2_page": padded[1].get("page", ""),
            "top3_doc": padded[2].get("source", ""),
            "top3_page": padded[2].get("page", ""),
            "top1_score": padded[0].get("score", ""),
            "top2_score": padded[1].get("score", ""),
            "top3_score": padded[2].get("score", ""),
            "recall_hit": compute_recall_hit(question_row, retrieved),
            "abstained": should_abstain(retrieved),
            "answer": answer,
            "latency_sec": f"{latency:.4f}",
            "groundedness_manual_1to5": "",
            "accuracy_manual": "",
            "notes": "",
        }
    )
    return record


def write_results(rows: List[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question",
        "module",
        "topic",
        "mode",
        "backend",
        "expected_doc",
        "expected_page",
        "top1_doc",
        "top1_page",
        "top2_doc",
        "top2_page",
        "top3_doc",
        "top3_page",
        "top1_score",
        "top2_score",
        "top3_score",
        "recall_hit",
        "abstained",
        "answer",
        "latency_sec",
        "groundedness_manual_1to5",
        "accuracy_manual",
        "notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GroundTruth evaluation")
    parser.add_argument("--index_path", default="./artifacts/groundtruth_index.pkl")
    parser.add_argument("--questions_csv", default="./evaluation/eval_questions.csv")
    parser.add_argument("--out_csv", default="./evaluation/eval_results.csv")
    parser.add_argument("--mode", choices=["rag_local", "rag_synth", "baseline", "both"], default="both")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    questions = read_questions(Path(args.questions_csv))
    modes = [args.mode] if args.mode != "both" else ["rag_local", "baseline"]

    all_rows: List[Dict[str, object]] = []
    for row in questions:
        for mode in modes:
            result = run_one_question(
                index_path=Path(args.index_path),
                question_row=row,
                mode=mode,
                top_k=args.top_k,
                model=args.model,
            )
            all_rows.append(result)
            print(f"Completed: {mode} | {row['question'][:70]}")

    write_results(all_rows, Path(args.out_csv))
    print(f"Saved results to: {args.out_csv}")


if __name__ == "__main__":
    main()
