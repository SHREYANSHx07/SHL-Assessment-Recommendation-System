from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from app.config import CATALOG_PATH, INDEX_PATH
from app.data_loader import load_catalog
from app.embedding import get_embedding_model
from app.models import Assessment


def _text_from_assessment(assessment: Assessment) -> str:
    """
    Build a descriptive text representation of an assessment for embedding.
    """
    parts: List[str] = [assessment.name]
    if assessment.description:
        parts.append(assessment.description)
    if assessment.test_type:
        parts.append(f"Test type: {assessment.test_type}")
    if assessment.category:
        parts.append(f"Category: {assessment.category}")
    return ". ".join(parts)


def build_index(catalog_path: Path, index_path: Path) -> None:
    """
    Build a dense retrieval index from the catalog at catalog_path and
    save it as a compressed NumPy archive at index_path.
    """
    catalog = load_catalog(catalog_path)
    items: List[Assessment] = list(catalog.values())

    if not items:
        raise RuntimeError(
            f"No assessments found in {catalog_path}. "
            "Ensure the crawler successfully scraped the catalog."
        )

    texts = [_text_from_assessment(a) for a in items]
    ids = [a.id for a in items]

    model = get_embedding_model()
    embeddings = model.encode(texts)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_path, embeddings=embeddings, ids=np.array(ids, dtype=object))

    print(f"Built index for {len(ids)} assessments at {index_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dense vector index for SHL assessment catalog."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to catalog JSON file (output of crawl_catalog).",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=INDEX_PATH,
        help="Output path for index .npz file.",
    )

    args = parser.parse_args()
    build_index(args.catalog, args.index)


if __name__ == "__main__":
    main()


