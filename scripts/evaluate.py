from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Set

import pandas as pd

from app.config import CATALOG_PATH, EXCEL_DATASET_PATH, INDEX_PATH, SUBMISSIONS_DIR


def _compute_mean_recall_at_k(
    pairs: Iterable[tuple[str, str]],
    engine,
    k: int,
) -> float:
    """
    Compute Mean Recall@K over a set of (query, assessment_url) pairs.
    """
    ground_truth: Dict[str, Set[str]] = defaultdict(set)
    for query, url in pairs:
        q = str(query).strip()
        u = str(url).strip()
        if not q or not u:
            continue
        ground_truth[q].add(u)

    recalls = []
    for query, urls in ground_truth.items():
        recs = engine.recommend(query, top_k=k)
        predicted_urls = {str(rec.assessment.url) for rec in recs}
        if not urls:
            continue
        common = predicted_urls & urls
        recall = len(common) / float(len(urls))
        recalls.append(recall)

    if not recalls:
        return 0.0
    return float(sum(recalls) / len(recalls))


def evaluate_and_submit(
    excel_path: Path,
    catalog_path: Path,
    index_path: Path,
    submission_path: Path,
    k: int,
) -> None:
    """
    Evaluate Mean Recall@K on the labeled train set and generate a
    submission CSV for the unlabeled test set.
    """
    # Ensure the recommendation engine uses the specified catalog/index paths.
    os.environ["CATALOG_PATH"] = str(catalog_path)
    os.environ["INDEX_PATH"] = str(index_path)

    from app.recommender import get_engine  # Imported after env vars are set.

    engine = get_engine()

    xls = pd.ExcelFile(excel_path)
    train_df = xls.parse("Train-Set")
    test_df = xls.parse("Test-Set")

    # Train-set evaluation
    train_pairs = list(zip(train_df["Query"], train_df["Assessment_url"]))
    mean_recall = _compute_mean_recall_at_k(train_pairs, engine, k=k)
    print(f"Mean Recall@{k:.0f} on train set: {mean_recall:.4f}")

    # Test-set predictions for submission
    rows = []
    for _, row in test_df.iterrows():
        query = str(row["Query"]).strip()
        if not query:
            continue
        recs = engine.recommend(query, top_k=k)
        for rec in recs:
            rows.append(
                {
                    "Query": query,
                    "Assessment_url": str(rec.assessment.url),
                }
            )

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df = pd.DataFrame(rows, columns=["Query", "Assessment_url"])
    submission_df.to_csv(submission_path, index=False)

    print(f"Wrote submission file with {len(submission_df)} rows to {submission_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate recommendation engine and generate submission CSV."
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=EXCEL_DATASET_PATH,
        help="Path to Gen_AI Dataset.xlsx containing Train-Set and Test-Set sheets.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to catalog JSON file.",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=INDEX_PATH,
        help="Path to dense index .npz file.",
    )
    parser.add_argument(
        "--submission",
        type=Path,
        default=SUBMISSIONS_DIR / "predictions.csv",
        help="Output path for submission CSV.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Top-K to use for evaluation and submission (default: 10).",
    )

    args = parser.parse_args()
    evaluate_and_submit(
        excel_path=args.excel,
        catalog_path=args.catalog,
        index_path=args.index,
        submission_path=args.submission,
        k=args.k,
    )


if __name__ == "__main__":
    main()


