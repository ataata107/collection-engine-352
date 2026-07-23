import pytest

from collection_engine.enums.locale import Locale
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.evaluation import CollectionEvaluation
from collection_engine.models.product import Product
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.models.user_context import UserContext
from collection_engine.services.personalization_scorer import (
    CategoryAffinityPersonalizationScorer,
)
from collection_engine.services.ranking_service import RankingService


@pytest.fixture
def retrieved_products() -> list[RetrievedProduct]:
    return [
        RetrievedProduct(
            product=Product(id="p1", title="Trail Running Shoes", category="Footwear"),
            score=0.9,
        ),
        RetrievedProduct(
            product=Product(id="p2", title="Espresso Machine", category="Kitchen"),
            score=0.8,
        ),
    ]


@pytest.fixture
def ranking_service() -> RankingService:
    return RankingService(
        personalization_scorer=CategoryAffinityPersonalizationScorer(), quality_weight=0.5
    )


def _evaluation(overall_score: float) -> CollectionEvaluation:
    return CollectionEvaluation(
        grounding_score=overall_score,
        relevance_score=overall_score,
        overall_score=overall_score,
        passed=overall_score >= 0.5,
        rationale="test fixture",
    )


def test_personalization_scorer_prefers_categories_the_shopper_engages_with(
    retrieved_products: list[RetrievedProduct],
):
    scorer = CategoryAffinityPersonalizationScorer()
    product_by_id = {retrieved.product.id: retrieved.product for retrieved in retrieved_products}
    footwear_fan = UserContext(user_id="u1", category_affinities={"Footwear": 0.9, "Kitchen": 0.1})
    collection = GeneratedCollection(
        title="Footwear", description="Shoes", locale=Locale.EN_US, product_ids=["p1"]
    )

    score = scorer.score(footwear_fan, collection, product_by_id)

    assert score == pytest.approx(0.9)


def test_rank_collections_orders_by_blended_quality_and_personalization(
    ranking_service: RankingService, retrieved_products: list[RetrievedProduct]
):
    footwear_fan = UserContext(user_id="u1", category_affinities={"Footwear": 1.0, "Kitchen": 0.0})

    high_quality_off_taste = GeneratedCollection(
        title="Kitchen Picks",
        description="Espresso Machine",
        locale=Locale.EN_US,
        product_ids=["p2"],
    )
    lower_quality_on_taste = GeneratedCollection(
        title="Footwear Picks",
        description="Trail Running Shoes",
        locale=Locale.EN_US,
        product_ids=["p1"],
    )

    ranked = ranking_service.rank_collections(
        user_context=footwear_fan,
        retrieved_products=retrieved_products,
        candidates=[
            (high_quality_off_taste, _evaluation(0.9)),
            (lower_quality_on_taste, _evaluation(0.6)),
        ],
    )

    assert [entry.collection.title for entry in ranked] == ["Footwear Picks", "Kitchen Picks"]
    assert [entry.rank for entry in ranked] == [1, 2]
    assert ranked[0].final_score > ranked[1].final_score


def test_rank_collections_without_candidates_raises(
    ranking_service: RankingService, retrieved_products: list[RetrievedProduct]
):
    with pytest.raises(ValueError):
        ranking_service.rank_collections(
            user_context=UserContext(user_id="u1"),
            retrieved_products=retrieved_products,
            candidates=[],
        )
