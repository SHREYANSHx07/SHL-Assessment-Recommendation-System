from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from .models import Assessment


def load_catalog(path: Path) -> Dict[str, Assessment]:
    """
    Load the assessment catalog from a JSON file into a dict keyed by assessment id.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Catalog file not found at {path}. "
            "Run `python -m scripts.crawl_catalog` first to build it."
        )

    with path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)

    catalog: Dict[str, Assessment] = {}
    for item in raw_items:
        assessment = Assessment(**item)
        catalog[assessment.id] = assessment
    return catalog


def save_catalog(items: Iterable[Assessment], path: Path) -> None:
    """
    Save a sequence of Assessment objects to disk as JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable: List[dict] = [a.model_dump() for a in items]
    with path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


__all__ = ["load_catalog", "save_catalog"]


