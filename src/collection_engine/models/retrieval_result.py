from pydantic import BaseModel

from collection_engine.models.product import Product


class RetrievedProduct(BaseModel):
    """A product returned by a similarity search, paired with its relevance score."""

    product: Product
    score: float
