from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import CATALOG_PATH, INDEX_PATH, DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from .data_loader import load_catalog
from .embedding import get_embedding_model
from .models import Assessment, Recommendation


@dataclass
class LoadedIndex:
    """In-memory representation of the dense retrieval index."""

    embeddings: np.ndarray
    ids: List[str]


def load_index(path=INDEX_PATH) -> LoadedIndex:
    """
    Load a precomputed dense index from disk.

    The index is expected to be stored as a compressed .npz file with two arrays:
    - embeddings: (N, D) float vectors
    - ids: (N,) string identifiers matching Assessment.id
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Index file not found at {path}. "
            "Run `python -m scripts.build_index` first to create it."
        )

    npz = np.load(path, allow_pickle=True)
    embeddings = np.asarray(npz["embeddings"], dtype="float32")
    raw_ids = npz["ids"]
    ids: List[str] = [str(x) for x in raw_ids.tolist()]
    return LoadedIndex(embeddings=embeddings, ids=ids)


class RecommendationEngine:
    """
    Dense retrieval based recommendation engine.
    """

    def __init__(self, catalog: Dict[str, Assessment], index: LoadedIndex) -> None:
        self.catalog = catalog
        self.index = index
        self._emb_model = get_embedding_model()

        # Normalize catalog embeddings once at startup.
        emb = index.embeddings.astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = emb / norms

    def _score(self, query: str) -> np.ndarray:
        """Compute cosine similarity scores between query and all catalog items."""
        q_emb = self._emb_model.encode_one(query).astype("float32")
        q_norm = np.linalg.norm(q_emb)
        if q_norm == 0:
            return np.zeros(self.embeddings.shape[0], dtype="float32")
        q_emb = q_emb / q_norm
        # Since both sides are L2 normalized, dot product == cosine similarity.
        return self.embeddings @ q_emb

    def recommend(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Recommendation]:
        """
        Return top_k recommendations (assessment + score) for the given query.
        """
        if self.embeddings.size == 0:
            return []

        if top_k < MIN_TOP_K or top_k > MAX_TOP_K:
            top_k = max(MIN_TOP_K, min(MAX_TOP_K, top_k))

        scores = self._score(query)
        k = min(top_k, scores.shape[0])
        if k <= 0:
            return []

        # Arg-partition for efficiency, then sort only the top-k slice.
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]

        recommendations: List[Recommendation] = []
        for i in idx:
            assessment_id = self.index.ids[i]
            assessment = self.catalog.get(assessment_id)
            if assessment is None:
                continue
            recommendations.append(
                Recommendation(assessment=assessment, score=float(scores[i]))
            )
        return recommendations


_engine: Optional[RecommendationEngine] = None


def get_engine() -> RecommendationEngine:
    """
    Lazily initialize and reuse a global RecommendationEngine instance.
    """
    global _engine
    if _engine is None:
        catalog = load_catalog(CATALOG_PATH)
        index = load_index(INDEX_PATH)
        _engine = RecommendationEngine(catalog=catalog, index=index)
    return _engine


__all__ = ["LoadedIndex", "load_index", "RecommendationEngine", "get_engine"]


