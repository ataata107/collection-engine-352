import json

from collection_engine.enums.locale import Locale
from collection_engine.models.collection import GeneratedCollection
from collection_engine.models.evaluation import CollectionEvaluation
from collection_engine.models.retrieval_result import RetrievedProduct
from collection_engine.prompts.judge_prompt import build_judge_prompt
from collection_engine.services.collection_judge import CollectionJudge

_PASS_THRESHOLD = 0.5


class EvaluationService:
    """Scores a generated collection against the evidence it should have
    been grounded in and the query it should address, via an LLM-as-judge
    completion call.

    This substitutes for human-labeled "is this a good collection?" data,
    which is expensive and rare, by grading each output against a rubric
    at generation time.
    """

    def __init__(self, judge: CollectionJudge) -> None:
        self._judge = judge

    def evaluate_collection(
        self,
        query: str,
        locale: Locale,
        retrieved_products: list[RetrievedProduct],
        collection: GeneratedCollection,
    ) -> CollectionEvaluation:
        if not retrieved_products:
            raise ValueError("evaluate_collection() requires at least one retrieved product")

        prompt = build_judge_prompt(query, locale, retrieved_products, collection)
        raw_response = self._judge.evaluate(prompt)

        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Judge returned non-JSON output: {raw_response!r}") from error

        grounding_score = payload["grounding_score"]
        relevance_score = payload["relevance_score"]
        overall_score = (grounding_score + relevance_score) / 2

        return CollectionEvaluation(
            grounding_score=grounding_score,
            relevance_score=relevance_score,
            overall_score=overall_score,
            passed=overall_score >= _PASS_THRESHOLD,
            rationale=payload["rationale"],
        )
