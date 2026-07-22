from collection_engine.models.product import Product
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.repositories.vector_repository import VectorRepository
from collection_engine.services.embedding_service import EmbeddingProvider


class RetrievalService:
    """Indexes a product catalog and answers top-k similarity queries.

    This is the retrieval leg of a retrieval-augmented generation pipeline:
    a downstream generation step would condition on the products this
    service returns rather than the full catalog.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_repository = vector_repository
        self._catalog: dict[str, Product] = {}

    def index_catalog(self, products: list[Product]) -> None:
        """Fit the embedding space on the catalog and store each product's vector."""
        self._catalog = {product.id: product for product in products}
        corpus = [product.searchable_text() for product in products]
        self._embedding_provider.fit(corpus)

        vectors = self._embedding_provider.embed(corpus)
        for product, vector in zip(products, vectors):
            self._vector_repository.upsert(product.id, vector)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedProduct]:
        """Return the `top_k` catalog products most relevant to `query`."""
        if not self._catalog:
            raise RuntimeError("index_catalog() must be called before retrieve()")

        query_vector = self._embedding_provider.embed([query])[0]
        matches = self._vector_repository.query(query_vector, top_k)

        return [
            RetrievedProduct(product=self._catalog[item_id], score=float(score))
            for item_id, score in matches
        ]
