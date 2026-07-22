from pydantic import BaseModel, Field

from collection_engine.enums.locale import Locale


class Product(BaseModel):
    """A single catalog item eligible for inclusion in a generated collection."""

    id: str
    title: str
    description: str = ""
    category: str = ""
    locale: Locale = Locale.EN_US
    attributes: dict[str, str] = Field(default_factory=dict)

    def searchable_text(self) -> str:
        """Concatenated text fields used as the embedding input for retrieval."""
        parts = [self.title, self.description, self.category]
        parts.extend(self.attributes.values())
        return " ".join(part for part in parts if part)
