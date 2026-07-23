from abc import ABC, abstractmethod

from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.product import Product
from collection_engine.models.user_context import UserContext

_NEUTRAL_AFFINITY = 0.5


class PersonalizationScorer(ABC):
    """Abstraction over how strongly a candidate collection matches a
    shopper's context, so the scoring strategy (rule-based here, a learned
    ranking model later) is swappable without touching the ranking
    pipeline that composes it."""

    @abstractmethod
    def score(
        self,
        user_context: UserContext,
        collection: GeneratedCollection,
        product_by_id: dict[str, Product],
    ) -> float:
        """Return a 0-1 personalization score for `collection` against
        `user_context`."""


class CategoryAffinityPersonalizationScorer(PersonalizationScorer):
    """Scores a collection by the shopper's average historical affinity
    for the categories of the products it contains.

    Categories the shopper has no recorded affinity for score neutrally
    (0.5) rather than zero, so an unrated category does not look like an
    actively disliked one.
    """

    def score(
        self,
        user_context: UserContext,
        collection: GeneratedCollection,
        product_by_id: dict[str, Product],
    ) -> float:
        if not collection.product_ids:
            return _NEUTRAL_AFFINITY

        affinities = [
            user_context.category_affinities.get(
                product_by_id[product_id].category, _NEUTRAL_AFFINITY
            )
            for product_id in collection.product_ids
            if product_id in product_by_id
        ]
        if not affinities:
            return _NEUTRAL_AFFINITY

        return sum(affinities) / len(affinities)
