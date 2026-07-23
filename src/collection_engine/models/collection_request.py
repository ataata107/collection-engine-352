from pydantic import BaseModel, Field

from collection_engine.enums.locale import Locale
from collection_engine.models.user_context import UserContext

_DEFAULT_CANDIDATE_TOP_KS = [3, 5]


class CollectionGenerationRequest(BaseModel):
    """Request to run the full retrieval -> generation -> evaluation ->
    ranking pipeline for a shopper query.

    Each value in `candidate_top_ks` produces one candidate collection by
    retrieving that many top products for `query` and generating a
    collection from them; ranking then blends each candidate's judged
    quality with its fit against `user_context` to pick a winner.
    """

    query: str
    locale: Locale
    user_context: UserContext
    candidate_top_ks: list[int] = Field(default_factory=lambda: list(_DEFAULT_CANDIDATE_TOP_KS))
