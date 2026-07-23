from pydantic import BaseModel, Field


class UserContext(BaseModel):
    """Personalization signal for a single shopper: how strongly they have
    historically engaged with each product category, on a 0-1 affinity
    scale. Used to re-score candidate collections against the shopper
    rather than treating generation output as final."""

    user_id: str
    category_affinities: dict[str, float] = Field(default_factory=dict)
