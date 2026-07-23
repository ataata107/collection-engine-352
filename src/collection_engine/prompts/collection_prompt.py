from collection_engine.enums.locale import Locale
from collection_engine.models.retrieval_result import RetrievedProduct

_RESPONSE_FORMAT_INSTRUCTION = (
    'Respond with a single JSON object: {"title": "...", "description": "..."}. '
    "Write both fields in the target locale's language and ground them only in "
    "the candidate products listed above - do not invent products."
)


def build_collection_prompt(
    query: str,
    locale: Locale,
    retrieved_products: list[RetrievedProduct],
) -> str:
    """Render the retrieval-augmented prompt an LLM uses to title and
    describe a themed collection, grounded only in retrieved evidence
    rather than the full catalog."""
    evidence = "\n".join(
        f"- {retrieved.product.title}: {retrieved.product.description}"
        for retrieved in retrieved_products
    )
    return (
        f"You are curating a themed product collection for locale {locale.value}.\n"
        f'Shopper query: "{query}"\n'
        f"Candidate products (retrieved, not the full catalog):\n{evidence}\n\n"
        f"{_RESPONSE_FORMAT_INSTRUCTION}"
    )
