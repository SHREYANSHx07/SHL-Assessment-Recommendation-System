from __future__ import annotations

import os
from pathlib import Path


# Project root (one level above the `app` package)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Common directories
DATA_DIR: Path = BASE_DIR / "data"
SUBMISSIONS_DIR: Path = BASE_DIR / "submissions"

# Core file paths (can be overridden via environment variables)
CATALOG_PATH: Path = Path(os.getenv("CATALOG_PATH", DATA_DIR / "catalog.json"))
INDEX_PATH: Path = Path(os.getenv("INDEX_PATH", DATA_DIR / "index.npz"))
EXCEL_DATASET_PATH: Path = Path(
    os.getenv("EXCEL_DATASET_PATH", BASE_DIR / "Gen_AI Dataset.xlsx")
)

# Embedding model configuration
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Recommendation limits
DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "10"))
MAX_TOP_K: int = int(os.getenv("MAX_TOP_K", "10"))
MIN_TOP_K: int = int(os.getenv("MIN_TOP_K", "1"))


__all__ = [
    "BASE_DIR",
    "DATA_DIR",
    "SUBMISSIONS_DIR",
    "CATALOG_PATH",
    "INDEX_PATH",
    "EXCEL_DATASET_PATH",
    "EMBEDDING_MODEL_NAME",
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "MIN_TOP_K",
]


