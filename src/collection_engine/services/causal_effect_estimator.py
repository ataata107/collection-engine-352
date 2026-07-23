from abc import ABC, abstractmethod

from collection_engine.models.causal import CausalEffectEstimate, InteractionLogEntry

_NO_EVIDENCE_EFFECT = 0.0


class CausalEffectEstimator(ABC):
    """Abstraction over how the causal effect of showing a collection in a
    given category is estimated from historical exposure logs, so the
    estimation strategy (inverse propensity weighting here, a doubly
    robust or model-based estimator later) is swappable without touching
    the callers that consume a `CausalEffectEstimate`."""

    @abstractmethod
    def estimate_effect(
        self, category: str, logs: list[InteractionLogEntry]
    ) -> CausalEffectEstimate:
        """Estimate the average treatment effect of exposing a collection
        in `category`, using `logs` as (possibly confounded) historical
        exposure data."""


class InversePropensityWeightingEstimator(CausalEffectEstimator):
    """Estimates the average treatment effect via inverse propensity
    weighting (IPW): each logged outcome is reweighted by the inverse
    probability that its exposure decision actually occurred, so that a
    category shown disproportionately to already-interested shoppers
    doesn't get credited with a causal lift it didn't earn.

    ATE_hat = (1/n) * sum_i [ T_i * Y_i / e_i  -  (1 - T_i) * Y_i / (1 - e_i) ]

    Categories with no matching logged entries return a neutral
    (zero-effect) estimate rather than raising, since "no evidence either
    way" should not look like "actively harmful" to a downstream consumer.
    """

    def estimate_effect(
        self, category: str, logs: list[InteractionLogEntry]
    ) -> CausalEffectEstimate:
        if not logs:
            raise ValueError("estimate_effect() requires at least one logged interaction")

        matching = [entry for entry in logs if entry.category == category]
        if not matching:
            return CausalEffectEstimate(
                category=category, estimated_effect=_NO_EVIDENCE_EFFECT, sample_size=0
            )

        weighted_outcomes = [
            entry.outcome / entry.propensity
            if entry.treated
            else -entry.outcome / (1.0 - entry.propensity)
            for entry in matching
        ]

        return CausalEffectEstimate(
            category=category,
            estimated_effect=sum(weighted_outcomes) / len(matching),
            sample_size=len(matching),
        )
