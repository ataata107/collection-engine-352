from pydantic import BaseModel, Field

from collection_engine.enums.locale import Locale


class GeneratedCollection(BaseModel):
    """An LLM-generated, retrieval-grounded themed product collection."""

    title: str
    description: str
    locale: Locale
    product_ids: list[str] = Field(default_factory=list)
