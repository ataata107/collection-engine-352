from pydantic import BaseModel

from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.evaluation import CollectionEvaluation


class RankedCollection(BaseModel):
    """A candidate collection after ranking: its quality evaluation and
    personalization score combined into a single final score, with its
    position among the other candidates for the same request."""

    collection: GeneratedCollection
    evaluation: CollectionEvaluation
    personalization_score: float
    final_score: float
    rank: int
