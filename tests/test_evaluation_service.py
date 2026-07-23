import pytest

from collection_engine.enums.locale import Locale
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.product import Product
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.services.collection_judge import TemplateCollectionJudge
from collection_engine.services.evaluation_service import EvaluationService


@pytest.fixture
def retrieved_products() -> list[RetrievedProduct]:
    return [
        RetrievedProduct(
            product=Product(
                id="p1",
                title="Trail Running Shoes",
                description="Lightweight shoes with grippy soles for muddy trails",
                category="Footwear",
            ),
            score=0.9,
        ),
        RetrievedProduct(
            product=Product(
                id="p2",
                title="Waterproof Hiking Boots",
                description="Ankle-high boots built for wet, rocky trails",
                category="Footwear",
            ),
            score=0.8,
        ),
    ]


@pytest.fixture
def evaluation_service() -> EvaluationService:
    return EvaluationService(judge=TemplateCollectionJudge())


def test_evaluate_collection_scores_grounded_relevant_output_highly(
    evaluation_service: EvaluationService, retrieved_products: list[RetrievedProduct]
):
    collection = GeneratedCollection(
        title="Collection: Trail Running Shoes & Waterproof Hiking Boots",
        description="Featuring Trail Running Shoes, Waterproof Hiking Boots.",
        locale=Locale.EN_US,
        product_ids=["p1", "p2"],
    )

    evaluation = evaluation_service.evaluate_collection(
        query="waterproof trail boots for hiking",
        locale=Locale.EN_US,
        retrieved_products=retrieved_products,
        collection=collection,
    )

    assert evaluation.grounding_score == 1.0
    assert evaluation.relevance_score > 0.5
    assert evaluation.overall_score > 0.5
    assert evaluation.passed is True


def test_evaluate_collection_scores_ungrounded_irrelevant_output_poorly(
    evaluation_service: EvaluationService, retrieved_products: list[RetrievedProduct]
):
    collection = GeneratedCollection(
        title="Collection: Kitchen Blenders & Coffee Mugs",
        description="Featuring appliances for your morning routine.",
        locale=Locale.EN_US,
        product_ids=["p1", "p2"],
    )

    evaluation = evaluation_service.evaluate_collection(
        query="waterproof trail boots for hiking",
        locale=Locale.EN_US,
        retrieved_products=retrieved_products,
        collection=collection,
    )

    assert evaluation.grounding_score == 0.0
    assert evaluation.relevance_score == 0.0
    assert evaluation.overall_score == 0.0
    assert evaluation.passed is False


def test_evaluate_collection_without_retrieved_products_raises(
    evaluation_service: EvaluationService,
):
    collection = GeneratedCollection(
        title="Anything", description="Anything", locale=Locale.EN_US, product_ids=[]
    )
    with pytest.raises(ValueError):
        evaluation_service.evaluate_collection(
            query="anything",
            locale=Locale.EN_US,
            retrieved_products=[],
            collection=collection,
        )
