"""UniGuide Lebanon — Automated Evaluation Framework.

Runs the eval_dataset through the RAG pipeline and computes:
- Hit Rate: % of questions where expected keywords appear in the answer
- Faithfulness: % of answers that do NOT contain forbidden keywords
- Topic-level accuracy breakdown
- Difficulty-level accuracy breakdown
- Per-question detail report

Usage:
    python eval.py                    # run full evaluation
    python eval.py --topic programs   # run only programs questions
    python eval.py --id P01 P02       # run specific question IDs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_dataset import EVAL_DATASET
from rag import RAG


def _check_keywords(answer: str, keywords: list[str], case_insensitive: bool = True) -> list[str]:
    """Return list of keywords that were NOT found in the answer."""
    if case_insensitive:
        answer = answer.lower()
    return [kw for kw in keywords if kw.lower() not in answer]


def run_eval(
    dataset: list[dict],
    rag: RAG,
    verbose: bool = True,
) -> dict:
    """Run evaluation and return metrics."""
    results = []
    total = len(dataset)
    hits = 0
    faithful = 0
    errors = 0
    topic_stats: dict[str, dict] = {}
    difficulty_stats: dict[str, dict] = {}

    for item in dataset:
        qid = item["id"]
        question = item["question"]
        expected = item.get("expected_keywords", [])
        forbidden = item["forbidden_keywords"]
        topic = item["topic"]
        difficulty = item["difficulty"]

        t0 = time.time()
        try:
            result = rag.answer(question)
            elapsed = time.time() - t0
            answer = result.get("answer", "")
        except Exception as exc:
            elapsed = time.time() - t0
            answer = f"[ERROR] {type(exc).__name__}: {exc}"
            errors += 1

        missing_expected = _check_keywords(answer, expected)
        # If the dataset has expected_keywords_any, at least one must be found.
        any_kw = item.get("expected_keywords_any", [])
        if any_kw:
            present_any = [kw for kw in any_kw if kw.lower() in answer.lower()]
            if not present_any:
                missing_expected.extend(any_kw)
        present_forbidden = [kw for kw in forbidden if kw.lower() in answer.lower()]

        is_hit = len(missing_expected) == 0
        is_faithful = len(present_forbidden) == 0

        if is_hit:
            hits += 1
        if is_faithful:
            faithful += 1

        # Topic stats
        if topic not in topic_stats:
            topic_stats[topic] = {"total": 0, "hits": 0, "faithful": 0}
        topic_stats[topic]["total"] += 1
        if is_hit:
            topic_stats[topic]["hits"] += 1
        if is_faithful:
            topic_stats[topic]["faithful"] += 1

        # Difficulty stats
        if difficulty not in difficulty_stats:
            difficulty_stats[difficulty] = {"total": 0, "hits": 0, "faithful": 0}
        difficulty_stats[difficulty]["total"] += 1
        if is_hit:
            difficulty_stats[difficulty]["hits"] += 1
        if is_faithful:
            difficulty_stats[difficulty]["faithful"] += 1

        status = "PASS" if (is_hit and is_faithful) else "FAIL"
        entry = {
            "id": qid,
            "question": question,
            "answer": answer[:200],
            "expected_missing": missing_expected,
            "forbidden_found": present_forbidden,
            "hit": is_hit,
            "faithful": is_faithful,
            "status": status,
            "time": round(elapsed, 2),
            "provider": result.get("provider", "unknown"),
        }
        results.append(entry)

        if verbose:
            print(f"\n{'='*70}")
            print(f"[{status}] {qid}: {question}")
            print(f"  Answer: {answer[:150]}...")
            print(f"  Time: {elapsed:.2f}s")
            if missing_expected:
                print(f"  MISSING expected: {missing_expected}")
            if present_forbidden:
                print(f"  FORBIDDEN found: {present_forbidden}")

    metrics = {
        "total": total,
        "hit_rate": round(hits / total * 100, 1) if total else 0,
        "faithfulness": round(faithful / total * 100, 1) if total else 0,
        "hits": hits,
        "faithful": faithful,
        "errors": errors,
        "topic_breakdown": {
            t: {
                "hit_rate": round(s["hits"] / s["total"] * 100, 1) if s["total"] else 0,
                "faithfulness": round(s["faithful"] / s["total"] * 100, 1) if s["total"] else 0,
                "total": s["total"],
            }
            for t, s in topic_stats.items()
        },
        "difficulty_breakdown": {
            d: {
                "hit_rate": round(s["hits"] / s["total"] * 100, 1) if s["total"] else 0,
                "faithfulness": round(s["faithful"] / s["total"] * 100, 1) if s["total"] else 0,
                "total": s["total"],
            }
            for d, s in difficulty_stats.items()
        },
        "results": results,
    }

    if verbose:
        print("\n\n" + "=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print(f"Total questions: {total}")
        print(f"Hit Rate: {metrics['hit_rate']}% ({hits}/{total})")
        print(f"Faithfulness: {metrics['faithfulness']}% ({faithful}/{total})")
        print(f"Errors: {errors}")
        print()
        print("--- Topic Breakdown ---")
        for t, s in metrics["topic_breakdown"].items():
            print(f"  {t:15s}  Hit: {s['hit_rate']:5.1f}%  Faithful: {s['faithfulness']:5.1f}%  (n={s['total']})")
        print()
        print("--- Difficulty Breakdown ---")
        for d, s in metrics["difficulty_breakdown"].items():
            print(f"  {d:15s}  Hit: {s['hit_rate']:5.1f}%  Faithful: {s['faithfulness']:5.1f}%  (n={s['total']})")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="UniGuide Evaluation Framework")
    parser.add_argument("--topic", help="Filter by topic (programs, tuition, scholarship, admission, general)")
    parser.add_argument("--id", nargs="+", help="Run specific question IDs")
    parser.add_argument("--output", help="Save results to JSON file")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-question output")
    args = parser.parse_args()

    dataset = EVAL_DATASET

    if args.topic:
        dataset = [d for d in dataset if d["topic"] == args.topic]
    if args.id:
        dataset = [d for d in dataset if d["id"] in args.id]

    if not dataset:
        print("No questions match the given filters.")
        sys.exit(1)

    print(f"Initializing RAG pipeline...")
    rag = RAG()
    print(f"Running {len(dataset)} questions...\n")

    metrics = run_eval(dataset, rag, verbose=not args.quiet)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
