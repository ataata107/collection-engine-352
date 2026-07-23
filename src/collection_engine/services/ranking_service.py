from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.evaluation import CollectionEvaluation
from collection_engine.models.ranked_collection import RankedCollection
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.models.user_context import UserContext
from collection_engine.services.personalization_scorer import PersonalizationScorer


class RankingService:
    """Combines each candidate collection's LLM-as-judge quality
    evaluation with a personalization score against the requesting
    shopper, and orders candidates by the blended result.

    Generation produces candidates; ranking decides which of them (and in
    what order) actually gets shown, so quality alone never has the final
    say over relevance to the specific shopper.
    """

    def __init__(
        self,
        personalization_scorer: PersonalizationScorer,
        quality_weight: float = 0.5,
    ) -> None:
        if not 0.0 <= quality_weight <= 1.0:
            raise ValueError("quality_weight must be between 0 and 1")
        self._personalization_scorer = personalization_scorer
        self._quality_weight = quality_weight
        self._personalization_weight = 1.0 - quality_weight

    def rank_collections(
        self,
        user_context: UserContext,
        retrieved_products: list[RetrievedProduct],
        candidates: list[tuple[GeneratedCollection, CollectionEvaluation]],
    ) -> list[RankedCollection]:
        if not candidates:
            raise ValueError("rank_collections() requires at least one candidate")

        product_by_id = {
            retrieved.product.id: retrieved.product for retrieved in retrieved_products
        }

        scored = []
        for collection, evaluation in candidates:
            personalization_score = self._personalization_scorer.score(
                user_context, collection, product_by_id
            )
            final_score = (
                self._quality_weight * evaluation.overall_score
                + self._personalization_weight * personalization_score
            )
            scored.append((collection, evaluation, personalization_score, final_score))

        scored.sort(key=lambda entry: entry[3], reverse=True)

        return [
            RankedCollection(
                collection=collection,
                evaluation=evaluation,
                personalization_score=personalization_score,
                final_score=final_score,
                rank=rank,
            )
            for rank, (collection, evaluation, personalization_score, final_score) in enumerate(
                scored, start=1
            )
        ]
