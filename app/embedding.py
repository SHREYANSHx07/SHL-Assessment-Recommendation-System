from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL_NAME


class EmbeddingModel:
    """
    Thin wrapper around SentenceTransformer for encoding text into dense vectors.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, device: Optional[str] = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Encode a batch of texts into L2-normalized embeddings."""
        text_list: List[str] = [t if isinstance(t, str) else str(t) for t in texts]
        embeddings: np.ndarray = self._model.encode(
            text_list,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype("float32")

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text string into a 1D embedding."""
        return self.encode([text])[0]


_singleton: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """
    Lazily create and cache a singleton embedding model instance.
    """
    global _singleton
    if _singleton is None:
        _singleton = EmbeddingModel()
    return _singleton


__all__ = ["EmbeddingModel", "get_embedding_model"]


