from pydantic import BaseModel, Field


class InteractionLogEntry(BaseModel):
    """A single historical exposure/outcome record for a product category:
    whether a collection in that category was shown (`treated`), the
    logged probability of that exposure decision (`propensity`), and the
    observed outcome (e.g. click/purchase, 0-1).

    Historical exposure is rarely random — shoppers already inclined
    toward a category tend to get shown more of it — so raw engagement
    rates conflate causal lift with pre-existing preference. Propensity
    is required and bounded away from 0/1 since it is used as an inverse
    weight.
    """

    category: str
    treated: bool
    propensity: float = Field(gt=0.0, lt=1.0)
    outcome: float = Field(ge=0.0, le=1.0)


class CausalEffectEstimate(BaseModel):
    """A category-level average treatment effect estimate, plus the
    number of logged interactions it was computed from."""

    category: str
    estimated_effect: float
    sample_size: int
