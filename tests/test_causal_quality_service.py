import pytest

from collection_engine.enums.locale import Locale
from collection_engine.models.causal import InteractionLogEntry
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.product import Product
from collection_engine.services.causal_effect_estimator import (
    InversePropensityWeightingEstimator,
)
from collection_engine.services.causal_quality_service import CausalQualityService


@pytest.fixture
def footwear_logs() -> list[InteractionLogEntry]:
    return [
        InteractionLogEntry(category="Footwear", treated=True, propensity=0.5, outcome=0.8),
        InteractionLogEntry(category="Footwear", treated=True, propensity=0.5, outcome=0.6),
        InteractionLogEntry(category="Footwear", treated=False, propensity=0.5, outcome=0.2),
        InteractionLogEntry(category="Footwear", treated=False, propensity=0.5, outcome=0.4),
    ]


def test_ipw_estimator_computes_propensity_weighted_effect(
    footwear_logs: list[InteractionLogEntry],
):
    estimator = InversePropensityWeightingEstimator()

    estimate = estimator.estimate_effect("Footwear", footwear_logs)

    # (0.8/0.5 + 0.6/0.5 - 0.2/0.5 - 0.4/0.5) / 4 == 0.4
    assert estimate.estimated_effect == pytest.approx(0.4)
    assert estimate.sample_size == 4


def test_ipw_estimator_returns_neutral_for_category_with_no_logs(
    footwear_logs: list[InteractionLogEntry],
):
    estimator = InversePropensityWeightingEstimator()

    estimate = estimator.estimate_effect("Kitchen", footwear_logs)

    assert estimate.estimated_effect == 0.0
    assert estimate.sample_size == 0


def test_ipw_estimator_without_any_logs_raises():
    estimator = InversePropensityWeightingEstimator()

    with pytest.raises(ValueError):
        estimator.estimate_effect("Footwear", [])


def test_causal_quality_service_averages_effect_across_collection_categories(
    footwear_logs: list[InteractionLogEntry],
):
    logs = footwear_logs + [
        InteractionLogEntry(category="Kitchen", treated=True, propensity=0.5, outcome=0.0),
        InteractionLogEntry(category="Kitchen", treated=False, propensity=0.5, outcome=0.0),
    ]
    service = CausalQualityService(InversePropensityWeightingEstimator())
    product_by_id = {
        "p1": Product(id="p1", title="Trail Running Shoes", category="Footwear"),
        "p2": Product(id="p2", title="Espresso Machine", category="Kitchen"),
    }
    collection = GeneratedCollection(
        title="Mixed",
        description="Shoes and coffee",
        locale=Locale.EN_US,
        product_ids=["p1", "p2"],
    )

    score = service.score_collection(collection, product_by_id, logs)

    # Footwear estimated_effect (0.4) and Kitchen estimated_effect (0.0), averaged.
    assert score == pytest.approx(0.2)


def test_causal_quality_service_without_logs_raises(footwear_logs: list[InteractionLogEntry]):
    service = CausalQualityService(InversePropensityWeightingEstimator())
    product_by_id = {"p1": Product(id="p1", title="Trail Running Shoes", category="Footwear")}
    collection = GeneratedCollection(
        title="Footwear", description="Shoes", locale=Locale.EN_US, product_ids=["p1"]
    )

    with pytest.raises(ValueError):
        service.score_collection(collection, product_by_id, [])
