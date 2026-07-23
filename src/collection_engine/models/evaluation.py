from pydantic import BaseModel


class CollectionEvaluation(BaseModel):
    """An LLM-as-judge quality assessment of a generated collection.

    Scores substitute for ground-truth labels ("is this a good collection?")
    that are expensive or impossible to collect at scale.
    """

    grounding_score: float
    relevance_score: float
    overall_score: float
    passed: bool
    rationale: str
