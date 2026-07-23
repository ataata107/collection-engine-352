from collection_engine.enums.locale import Locale
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.retrieval_result import RetrievedProduct

_RESPONSE_FORMAT_INSTRUCTION = (
    "Respond with a single JSON object: "
    '{"grounding_score": <0-1>, "relevance_score": <0-1>, "rationale": "..."}. '
    "grounding_score is the fraction of candidate products the collection's "
    "title and description actually reference (no invented products). "
    "relevance_score is how well the title and description address the "
    "shopper query. rationale is a one-sentence justification."
)


def build_judge_prompt(
    query: str,
    locale: Locale,
    retrieved_products: list[RetrievedProduct],
    collection: GeneratedCollection,
) -> str:
    """Render the rubric-grounded prompt an LLM-as-judge uses to score a
    generated collection against the evidence it should have been grounded
    in, standing in for a human quality label."""
    evidence = "\n".join(
        f"- {retrieved.product.title}: {retrieved.product.description}"
        for retrieved in retrieved_products
    )
    return (
        f"You are grading a themed product collection for locale {locale.value}.\n"
        f'Shopper query: "{query}"\n'
        f"Candidate products (retrieved, not the full catalog):\n{evidence}\n\n"
        f"Collection under evaluation:\n"
        f"Title: {collection.title}\n"
        f"Description: {collection.description}\n\n"
        f"{_RESPONSE_FORMAT_INSTRUCTION}"
    )
