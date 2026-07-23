import json

from collection_engine.enums.locale import Locale
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.prompts.collection_prompt import build_collection_prompt
from collection_engine.services.collection_generator import CollectionGenerator


class GenerationService:
    """Generates a themed, retrieval-grounded collection title and
    description via an LLM completion call.

    This is the generation leg of a retrieval-augmented generation
    pipeline: it conditions the LLM only on products a retrieval step has
    already selected, not the full catalog.
    """

    def __init__(self, generator: CollectionGenerator) -> None:
        self._generator = generator

    def generate_collection(
        self,
        query: str,
        locale: Locale,
        retrieved_products: list[RetrievedProduct],
    ) -> GeneratedCollection:
        if not retrieved_products:
            raise ValueError("generate_collection() requires at least one retrieved product")

        prompt = build_collection_prompt(query, locale, retrieved_products)
        raw_response = self._generator.complete(prompt)

        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Generator returned non-JSON output: {raw_response!r}") from error

        return GeneratedCollection(
            title=payload["title"],
            description=payload["description"],
            locale=locale,
            product_ids=[retrieved.product.id for retrieved in retrieved_products],
        )
