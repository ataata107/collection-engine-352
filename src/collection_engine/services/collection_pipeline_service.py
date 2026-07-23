from collection_engine.enums.locale import Locale
from collection_engine.models.ranked_collection import RankedCollection
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.models.user_context import UserContext
from collection_engine.services.evaluation_service import EvaluationService
from collection_engine.services.generation_service import GenerationService
from collection_engine.services.ranking_service import RankingService
from collection_engine.services.retrieval_service import RetrievalService


class CollectionPipelineService:
    """Composes retrieval, generation, LLM-as-judge evaluation, and ranking
    into the single end-to-end flow the API exposes: for a shopper query,
    produce a quality- and personalization-ranked list of candidate
    collections.

    Each `candidate_top_ks` value defines one candidate: retrieve that many
    products for the query, generate a collection from them, and judge it.
    Varying the retrieval breadth per candidate stands in for the different
    retrieval or sampling strategies a production system would use to
    produce multiple candidates worth ranking against each other.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
        evaluation_service: EvaluationService,
        ranking_service: RankingService,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._generation_service = generation_service
        self._evaluation_service = evaluation_service
        self._ranking_service = ranking_service

    def generate_ranked_collections(
        self,
        query: str,
        locale: Locale,
        user_context: UserContext,
        candidate_top_ks: list[int],
    ) -> list[RankedCollection]:
        if not candidate_top_ks:
            raise ValueError("generate_ranked_collections() requires at least one candidate_top_k")

        candidates = []
        broadest_retrieved: list[RetrievedProduct] = []

        for top_k in candidate_top_ks:
            retrieved_products = self._retrieval_service.retrieve(query, top_k)
            collection = self._generation_service.generate_collection(
                query, locale, retrieved_products
            )
            evaluation = self._evaluation_service.evaluate_collection(
                query, locale, retrieved_products, collection
            )
            candidates.append((collection, evaluation))

            if len(retrieved_products) > len(broadest_retrieved):
                broadest_retrieved = retrieved_products

        return self._ranking_service.rank_collections(
            user_context, broadest_retrieved, candidates
        )
