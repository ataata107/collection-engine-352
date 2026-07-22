from abc import ABC, abstractmethod

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingProvider(ABC):
    """Abstraction over text-to-vector embedding, so the retrieval layer is
    swappable between a local model (used here) and a hosted embedding API."""

    @abstractmethod
    def fit(self, corpus: list[str]) -> None:
        """Learn the embedding space from a representative text corpus."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Map texts to vectors in the space learned by `fit`."""


class TfidfEmbeddingProvider(EmbeddingProvider):
    """Deterministic, dependency-light embedding provider backed by TF-IDF.

    Stands in for a hosted embedding model (e.g. a sentence-transformer or an
    LLM embedding endpoint) so the rest of the retrieval pipeline can be
    developed and tested without network access or API credentials.
    """

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer()
        self._is_fitted = False

    def fit(self, corpus: list[str]) -> None:
        self._vectorizer.fit(corpus)
        self._is_fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("EmbeddingProvider.fit() must be called before embed()")
        return self._vectorizer.transform(texts).toarray()
