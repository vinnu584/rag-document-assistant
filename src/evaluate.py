"""Evaluate retrieval quality on a labelled question set.

For each question we know which PEP(s) contain the answer. A retriever gets a "hit@k" if a
chunk from a correct PEP appears in its top-k results. MRR (mean reciprocal rank) rewards
putting the first correct chunk near the top.

Usage:
    python src/evaluate.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import Retriever, load_chunks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "questions.json"
REPORTS = ROOT / "reports"
METHODS = ["bm25", "tfidf", "hybrid"]
KS = [1, 3, 5]


def evaluate(retriever: Retriever, questions: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_q = [], []
    for method in METHODS:
        hits = {k: 0 for k in KS}
        rr_sum = 0.0
        for q in questions:
            results = retriever.search(q["question"], k=10, method=method)
            ranks = [i for i, c in enumerate(results, 1) if c["pep"] in q["pep"]]
            first = ranks[0] if ranks else None
            for k in KS:
                hits[k] += int(first is not None and first <= k)
            rr_sum += 1 / first if first else 0
            per_q.append(
                {
                    "method": method,
                    "question": q["question"],
                    "expected": q["pep"],
                    "top1_pep": results[0]["pep"],
                    "first_correct_rank": first,
                }
            )
        n = len(questions)
        rows.append({"method": method, **{f"hit@{k}": round(hits[k] / n, 3) for k in KS}, "MRR": round(rr_sum / n, 3)})
    return pd.DataFrame(rows).set_index("method"), pd.DataFrame(per_q)


def main():
    questions = json.loads(QUESTIONS.read_text())
    retriever = Retriever(load_chunks())
    summary, per_q = evaluate(retriever, questions)
    print(f"{len(questions)} questions, {len(retriever.chunks)} chunks\n")
    print(summary.to_string())

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    (REPORTS / "retrieval_metrics.json").write_text(
        json.dumps(
            {
                "n_questions": len(questions),
                "n_chunks": len(retriever.chunks),
                "results": summary.reset_index().to_dict(orient="records"),
            },
            indent=2,
        )
    )
    per_q.to_csv(REPORTS / "retrieval_per_question.csv", index=False)
    misses = per_q[(per_q["method"] == "hybrid") & (per_q["first_correct_rank"] != 1)]
    if len(misses):
        print("\nHybrid questions where the top result was not from the expected PEP:")
        print(misses[["question", "expected", "top1_pep", "first_correct_rank"]].to_string(index=False))

    ax = summary[[f"hit@{k}" for k in KS] + ["MRR"]].T.plot.bar(
        figsize=(7, 4), color=["#a9c5d9", "#6c9fc4", "#2a6f97"], rot=0
    )
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Retrieval quality on {len(questions)} labelled questions")
    ax.legend(title="retriever")
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.01), ha="center", fontsize=7
        )
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "retrieval_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
