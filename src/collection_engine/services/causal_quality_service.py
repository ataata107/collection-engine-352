from collection_engine.models.causal import InteractionLogEntry
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.product import Product
from collection_engine.services.causal_effect_estimator import CausalEffectEstimator

_NEUTRAL_CAUSAL_SCORE = 0.0


class CausalQualityService:
    """Scores a candidate collection by the causally-estimated incremental
    value (via a swappable `CausalEffectEstimator`) of the categories it
    covers, rather than by raw historical engagement — which can look
    strong for a category simply because it was disproportionately shown
    to shoppers already inclined to engage with it.

    This is a distinct quality signal from `EvaluationService`'s
    LLM-as-judge grounding/relevance score: a collection can be
    well-grounded and relevant yet cover a category with no demonstrated
    causal lift, which is exactly the kind of correlation-vs-causation
    gap raw engagement metrics can't tell apart.
    """

    def __init__(self, estimator: CausalEffectEstimator) -> None:
        self._estimator = estimator

    def score_collection(
        self,
        collection: GeneratedCollection,
        product_by_id: dict[str, Product],
        logs: list[InteractionLogEntry],
    ) -> float:
        if not logs:
            raise ValueError("score_collection() requires at least one logged interaction")

        categories = [
            product_by_id[product_id].category
            for product_id in collection.product_ids
            if product_id in product_by_id
        ]
        if not categories:
            return _NEUTRAL_CAUSAL_SCORE

        effect_by_category = {
            category: self._estimator.estimate_effect(category, logs).estimated_effect
            for category in set(categories)
        }

        return sum(effect_by_category[category] for category in categories) / len(categories)
