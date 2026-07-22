from abc import ABC, abstractmethod

import numpy as np


class VectorRepository(ABC):
    """Persistence abstraction for embedding vectors, decoupling retrieval
    logic from a specific vector store (in-memory here; pgvector, FAISS, or a
    managed vector DB in a production deployment)."""

    @abstractmethod
    def upsert(self, item_id: str, vector: np.ndarray) -> None:
        """Insert or replace the vector stored for `item_id`."""

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return up to `top_k` (item_id, cosine_similarity) pairs, best first."""


class InMemoryVectorRepository(VectorRepository):
    """Cosine-similarity search over vectors held in a process-local dict."""

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}

    def upsert(self, item_id: str, vector: np.ndarray) -> None:
        self._vectors[item_id] = vector

    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self._vectors:
            return []

        item_ids = list(self._vectors.keys())
        matrix = np.stack([self._vectors[item_id] for item_id in item_ids])
        scores = self._cosine_similarity(matrix, vector)

        ranked = sorted(zip(item_ids, scores), key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _cosine_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
        matrix_norms = np.linalg.norm(matrix, axis=1)
        query_norm = np.linalg.norm(query)
        denominator = matrix_norms * query_norm
        # Avoid division by zero for zero-vectors (e.g. empty/OOV text).
        safe_denominator = np.where(denominator == 0, 1, denominator)
        return (matrix @ query) / safe_denominator
