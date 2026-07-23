import pytest

from collection_engine.enums.locale import Locale
from collection_engine.models.product import Product
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.services.collection_generator import TemplateCollectionGenerator
from collection_engine.services.generation_service import GenerationService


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
def generation_service() -> GenerationService:
    return GenerationService(generator=TemplateCollectionGenerator())


def test_generate_collection_grounds_output_in_retrieved_products(
    generation_service: GenerationService, retrieved_products: list[RetrievedProduct]
):
    collection = generation_service.generate_collection(
        query="waterproof trail boots for hiking",
        locale=Locale.EN_US,
        retrieved_products=retrieved_products,
    )

    assert "Trail Running Shoes" in collection.title
    assert "Waterproof Hiking Boots" in collection.title
    assert collection.product_ids == ["p1", "p2"]
    assert collection.locale == Locale.EN_US


def test_generate_collection_varies_phrasing_by_locale(
    generation_service: GenerationService, retrieved_products: list[RetrievedProduct]
):
    collection = generation_service.generate_collection(
        query="Wanderschuhe für nasse Wege",
        locale=Locale.DE_DE,
        retrieved_products=retrieved_products,
    )

    assert collection.title.startswith("Kollektion:")
    assert collection.description.startswith("Mit ")
    assert collection.locale == Locale.DE_DE


def test_generate_collection_without_retrieved_products_raises(
    generation_service: GenerationService,
):
    with pytest.raises(ValueError):
        generation_service.generate_collection(
            query="anything", locale=Locale.EN_US, retrieved_products=[]
        )
