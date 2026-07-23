import json
import re
from abc import ABC, abstractmethod

_QUERY_LINE_PATTERN = re.compile(r'Shopper query: "(?P<query>.*?)"')
_EVIDENCE_LINE_PATTERN = re.compile(r"^- (?P<title>.+?): ", re.MULTILINE)
_TITLE_LINE_PATTERN = re.compile(r"^Title: (?P<title>.*)$", re.MULTILINE)
_DESCRIPTION_LINE_PATTERN = re.compile(r"^Description: (?P<description>.*)$", re.MULTILINE)
_SIGNIFICANT_WORD_PATTERN = re.compile(r"[^\W\d_]{4,}", re.UNICODE)


class CollectionJudge(ABC):
    """Abstraction over an LLM-as-judge completion call, so the evaluation
    layer is swappable between a deterministic local stand-in (used here)
    and a hosted LLM API."""

    @abstractmethod
    def evaluate(self, prompt: str) -> str:
        """Return raw generated text (expected to be a JSON object with
        `grounding_score`, `relevance_score`, and `rationale` fields) for
        `prompt`."""


class TemplateCollectionJudge(CollectionJudge):
    """Deterministic, offline stand-in for an LLM-as-judge completion
    endpoint.

    Parses the query, candidate-product evidence, and the collection under
    evaluation out of the judge prompt (as produced by `build_judge_prompt`)
    and scores it with simple lexical-overlap heuristics, so the evaluation
    pipeline can be developed and tested without network access, API
    credentials, or human-labeled "good collection" examples.
    """

    def evaluate(self, prompt: str) -> str:
        query_match = _QUERY_LINE_PATTERN.search(prompt)
        title_match = _TITLE_LINE_PATTERN.search(prompt)
        description_match = _DESCRIPTION_LINE_PATTERN.search(prompt)

        evidence_titles = _EVIDENCE_LINE_PATTERN.findall(prompt)
        query = query_match.group("query") if query_match else ""
        output_text = " ".join(
            [
                title_match.group("title") if title_match else "",
                description_match.group("description") if description_match else "",
            ]
        ).lower()

        grounding_score = self._fraction_referenced(evidence_titles, output_text)
        relevance_score = self._fraction_referenced(
            _SIGNIFICANT_WORD_PATTERN.findall(query), output_text
        )

        rationale = (
            f"Referenced {round(grounding_score * len(evidence_titles))}/"
            f"{len(evidence_titles)} candidate products; "
            f"grounding={grounding_score:.2f}, relevance={relevance_score:.2f}."
        )

        return json.dumps(
            {
                "grounding_score": grounding_score,
                "relevance_score": relevance_score,
                "rationale": rationale,
            }
        )

    @staticmethod
    def _fraction_referenced(needles: list[str], haystack: str) -> float:
        if not needles:
            return 1.0
        matches = sum(1 for needle in needles if needle.lower() in haystack)
        return matches / len(needles)
