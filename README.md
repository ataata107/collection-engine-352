# Collection Engine

A small, working demonstration of a retrieval-augmented pipeline for
generating themed collections of items from a catalog: retrieve relevant
candidates, generate a multilingual title and grouping for them with an LLM,
score/rank the result, and evaluate output quality with an LLM-as-judge —
the kind of pipeline needed when labeled training data for "is this a good
collection?" is sparse or doesn't exist.

## Why this shape

Building a system like this end-to-end surfaces a common set of hard
problems:

- **Retrieval** over a catalog where relevance is fuzzy and multi-attribute
  (title, description, category), not a single keyword match.
- **Generation** conditioned on retrieved evidence rather than the whole
  catalog (retrieval-augmented generation), including multilingual output
  since catalogs span locales.
- **Evaluation without ground truth** — using an LLM as a judge against a
  rubric, since human-labeled "good collection" examples are expensive and
  rare.
- **Ranking / personalization** — scoring candidate collections against a
  context (query, user, locale) rather than treating generation output as
  final.

Each concern is implemented as a swappable component behind an interface
(embedding provider, vector store, generator, judge) so the underlying
implementation — a local model today, a hosted API tomorrow — can change
without touching the pipeline that composes them.

## Status

This project is built incrementally. Implemented so far:

- [x] **Retrieval** — catalog indexing and top-k similarity search
      (`collection_engine/services/retrieval_service.py`), backed by a
      swappable embedding provider (`services/embedding_service.py`, TF-IDF
      today) and vector store (`repositories/vector_repository.py`,
      in-memory today).
- [x] **Generation** — retrieval-grounded collection titling
      (`collection_engine/services/generation_service.py`), backed by a
      swappable LLM completion provider
      (`services/collection_generator.py`, a deterministic offline
      stand-in today) and a prompt template
      (`prompts/collection_prompt.py`) that requests locale-specific,
      multilingual JSON output grounded only in retrieved evidence.
- [x] **LLM-as-judge quality evaluation** — rubric-based scoring of a
      generated collection's grounding (does it reference the retrieved
      evidence and nothing else?) and query relevance
      (`collection_engine/services/evaluation_service.py`), backed by a
      swappable judge provider (`services/collection_judge.py`, a
      deterministic offline stand-in today) and a prompt template
      (`prompts/judge_prompt.py`), so output quality is graded without
      needing human-labeled "good collection" examples.
- [x] **Ranking / personalization** — blending each candidate collection's
      LLM-as-judge quality score with a personalization score against a
      shopper context (`collection_engine/services/ranking_service.py`),
      backed by a swappable personalization scorer
      (`services/personalization_scorer.py`, a category-affinity rule
      today, a learned ranking model tomorrow), so the highest-quality
      candidate does not automatically win if it doesn't match the
      shopper.
- [x] **API layer** — a FastAPI app (`collection_engine/api/app.py`) exposing
      `POST /collections/generate`, which ties all four legs together for a
      shopper query: retrieve, generate, and judge one candidate collection
      per requested retrieval breadth (`candidate_top_ks`), then rank the
      candidates against the requesting shopper's `user_context` and return
      them best-first. Route handling
      (`collection_engine/controllers/collection_controller.py`) stays a
      thin orchestration layer; the actual composition logic lives in
      `collection_engine/services/collection_pipeline_service.py`, and
      service wiring is centralized in
      `collection_engine/api/dependencies.py` so swapping any leg's
      concrete implementation (e.g. a hosted LLM instead of the offline
      stand-ins) only touches that one module. The catalog itself is served
      from a swappable `CatalogRepository`
      (`repositories/catalog_repository.py`, a small static multi-locale
      catalog today, a product database in production).
- [x] **Causal quality scoring** — a category-level average treatment
      effect estimate (`collection_engine/services/causal_quality_service.py`)
      of showing a collection, computed via inverse propensity weighting
      over logged (treatment, propensity, outcome) exposure records
      (`services/causal_effect_estimator.py`,
      `InversePropensityWeightingEstimator`) rather than raw engagement
      rates, which conflate causal lift with the fact that shoppers
      already inclined toward a category tend to get shown more of it.
      Built and tested as a standalone leg behind a swappable
      `CausalEffectEstimator` interface, the same pattern as the other
      legs; wiring it into `RankingService`/the API as a third blended
      signal alongside LLM-as-judge quality and personalization is a
      planned next step.

## Project layout

```
src/collection_engine/
  api/           # FastAPI app + dependency wiring (composition root)
  controllers/   # HTTP route handlers (thin, orchestration only)
  config/        # runtime configuration
  enums/         # fixed value sets (e.g. Locale)
  models/        # data structures (Product, RetrievedProduct, ...)
  repositories/  # persistence abstractions (vector store, catalog, ...)
  services/      # business logic (embedding, retrieval, pipeline, ...)
  prompts/       # LLM prompt templates, kept separate from application logic
  utils/         # small stateless helpers
tests/
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Trying the API

```bash
uvicorn collection_engine.api.app:app --reload
```

Then, with the server running:

```bash
curl -X POST http://127.0.0.1:8000/collections/generate \
  -H "Content-Type: application/json" \
  -d '{
    "query": "hiking gear for cold mountain trails",
    "locale": "en-US",
    "user_context": {"user_id": "shopper-1", "category_affinities": {"footwear": 0.9, "outerwear": 0.9}},
    "candidate_top_ks": [2, 5]
  }'
```

This returns candidate collections (one per `candidate_top_ks` value) best-first,
each with its LLM-as-judge evaluation and personalization score.
