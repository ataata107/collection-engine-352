import pytest

from collection_engine.models.product import Product
from collection_engine.repositories.vector_repository import InMemoryVectorRepository
from collection_engine.services.embedding_service import TfidfEmbeddingProvider
from collection_engine.services.retrieval_service import RetrievalService


@pytest.fixture
def catalog() -> list[Product]:
    return [
        Product(
            id="p1",
            title="Trail Running Shoes",
            description="Lightweight shoes with grippy soles for muddy trails",
            category="Footwear",
        ),
        Product(
            id="p2",
            title="Waterproof Hiking Boots",
            description="Ankle-high boots built for wet, rocky trails",
            category="Footwear",
        ),
        Product(
            id="p3",
            title="Stainless Steel Water Bottle",
            description="Insulated bottle that keeps drinks cold for 24 hours",
            category="Hydration",
        ),
        Product(
            id="p4",
            title="Wireless Noise-Cancelling Headphones",
            description="Over-ear headphones with active noise cancellation",
            category="Electronics",
        ),
    ]


@pytest.fixture
def retrieval_service(catalog: list[Product]) -> RetrievalService:
    service = RetrievalService(
        embedding_provider=TfidfEmbeddingProvider(),
        vector_repository=InMemoryVectorRepository(),
    )
    service.index_catalog(catalog)
    return service


def test_retrieve_ranks_relevant_products_first(retrieval_service: RetrievalService):
    results = retrieval_service.retrieve("waterproof trail boots for hiking", top_k=2)

    assert len(results) == 2
    returned_ids = {result.product.id for result in results}
    assert "p2" in returned_ids
    assert "p3" not in returned_ids


def test_retrieve_respects_top_k(retrieval_service: RetrievalService):
    results = retrieval_service.retrieve("shoes", top_k=1)

    assert len(results) == 1


def test_retrieve_scores_are_descending(retrieval_service: RetrievalService):
    results = retrieval_service.retrieve("noise cancelling headphones", top_k=4)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_before_index_raises():
    service = RetrievalService(
        embedding_provider=TfidfEmbeddingProvider(),
        vector_repository=InMemoryVectorRepository(),
    )

    with pytest.raises(RuntimeError):
        service.retrieve("anything")


def test_embed_before_fit_raises():
    provider = TfidfEmbeddingProvider()

    with pytest.raises(RuntimeError):
        provider.embed(["some text"])
